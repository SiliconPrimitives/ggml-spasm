#define _POSIX_C_SOURCE 200809L

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-const-variable"
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#pragma GCC diagnostic pop

#include <spasm/spasm.h>

#include "kernels_embed.h"

#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SPASM_MAX_DEVICES 16
#define SPASM_BUFFER_ALIGN 256u
#define SPASM_SYNC_TIMEOUT_MS 120000u
#define SPASM_RING_FLUSH_THRESHOLD 16384u

/* ========================================================================= */
/* Kernarg layouts (must match ggml-spasm/kernels .spasm files)              */
/* ========================================================================= */

struct ka_mul_mat {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t r2_shift;
    uint32_t m;
    uint32_t n;
    uint64_t ptr_bias;
    uint32_t bias_nb1;
    uint32_t pad_bias;
};

struct ka_binary {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t n;
    uint32_t nb_a;
    uint32_t nb_b;
    uint32_t nb_c;
    uint32_t nb_a1;
    uint32_t nb_b1;
    uint32_t nb_c1;
    uint32_t nb_a2;
    uint32_t nb_b2;
    uint32_t nb_c2;
};

struct ka_dma_copy {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n_u32;
    uint32_t pad[3];
};

struct ka_scale {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n;
    float    scale;
    float    bias;
    uint32_t pad;
};

struct ka_quantize_q8_1 {
    uint64_t ptr_src;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint32_t n_blks;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t n_cols;
    uint32_t k_bytes;
    uint32_t pad;
};

struct ka_mul_mat_q8_1 {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint64_t ptr_c;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t r2_shift;
    uint32_t m;
    uint32_t n;
    uint64_t ptr_lut;
};

struct ka_unary {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n;
    uint32_t pad;
};

struct ka_cpy {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n;
    uint32_t src_nb0;
    uint32_t dst_nb0;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pad[5];
};

struct ka_rms_norm {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne00;
    float    eps;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    float    inv_ne00;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pad;
    float    post_scale;
    uint32_t pad2[3];
};

struct ka_l2_norm_clip {
    uint64_t ptr_src;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint32_t ne00;
    float    eps;
    float    out_scale;
    uint32_t src_nb1;
    uint32_t src_nb2;
    uint32_t w_nb1;
    uint32_t w_nb2;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t pad;
};

struct ka_inkling_conv {
    uint64_t ptr_past;
    uint64_t ptr_cur;
    uint64_t ptr_cell;
    uint64_t ptr_w;
    uint64_t ptr_dyn;
    uint64_t ptr_res;
    uint64_t ptr_dst;
    uint32_t n_ch;
    float    inv_sqrt;
    uint32_t head_shift;
    uint32_t past_nb1;
    uint32_t w_nb1;
    uint32_t pad;
};

struct ka_inkling_ctrl {
    uint64_t ptr_cur;
    uint64_t ptr_msg;
    uint64_t ptr_f;
    uint64_t ptr_g;
    uint64_t ptr_dst;
    uint32_t n_elem;
    uint32_t pad[5];
};

struct ka_situ {
    uint64_t ptr_gate;
    uint64_t ptr_up;
    uint64_t ptr_dst;
    uint32_t ne0;
    float    inv_beta;
    float    beta;
    float    inv_lb;
    float    lb;
    uint32_t g_nb1;
    uint32_t g_nb2;
    uint32_t u_nb1;
    uint32_t u_nb2;
    uint32_t d_nb1;
    uint32_t d_nb2;
    uint32_t pad[3];
};

struct ka_layernorm {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne00;
    float    eps;
    uint32_t src_nb0;
    uint32_t dst_nb0;
    float    inv_ne00;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pad[3];
};

struct ka_unary_ext {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n;
    uint32_t op_id;
    uint32_t flags;
    uint32_t src_nb0;
    uint32_t dst_nb0;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    float    p0;
    float    p1;
    float    p2;
    float    p3;
    uint32_t pad[3];
};

struct ka_glu_ext {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t nc;
    uint32_t nb_a1;
    uint32_t nb_b1;
    uint32_t nb_c1;
    uint32_t op_id;
    uint32_t dtype;
    float    alpha;
    float    limit;
    uint32_t pad[2];
};

struct ka_weighted_sum {
    uint64_t ptr_x;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t n_used;
    uint32_t x_nb1;
    uint32_t x_nb2;
    uint32_t w_nb1;
    uint32_t w_nb2;
    uint32_t dst_nb1;
    uint32_t pad[3];
};

struct ka_unary_mul {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_dst;
    uint32_t n;
    uint32_t mode;
    uint64_t ptr_add;
    uint32_t pad[2];
};

struct ka_gdn_gate {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint64_t ptr_dst;
    uint32_t n;
    uint32_t pad[3];
};

struct ka_topk_moe {
    uint64_t ptr_logits;
    uint64_t ptr_bias;
    uint64_t ptr_ids;
    uint64_t ptr_weights;
    uint32_t n_exp;
    uint32_t n_used;
    uint32_t logits_nb1;
    uint32_t ids_nb1;
    uint32_t weights_nb1;
    uint32_t flags;
    float    clamp_min;
    float    clamp_max;
};

struct ka_rms_norm_mul {
    uint64_t ptr_src;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint32_t ne00;
    float    eps;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    float    inv_ne00;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    float    scale;
    uint32_t w_nb1;
    uint32_t pad0;
};

struct ka_rms_norm_mul_q8_1 {
    uint64_t ptr_src;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint32_t ne00;
    float    eps;
    float    inv_ne00;
    float    scale;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t w_nb1;
    uint32_t nrows;
};

struct ka_dsv4_hc_pre_q8_1 {
    uint64_t ptr_x;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint32_t n_embd;
    uint32_t hc;
    float    scale;
    uint32_t gated;
    uint32_t nbx1;
    uint32_t nbx2;
    uint32_t nbw1;
    uint32_t nbw2;
    uint32_t nbd1;
    uint32_t pad;
};

struct ka_mm_f16_k4_m1 {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_d;
    uint32_t N;
    uint32_t nb02;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
};

struct ka_add_rms_norm_mul {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_add_out;
    uint64_t ptr_w;
    uint64_t ptr_norm_out;
    uint32_t ne00;
    float    eps;
    float    inv_ne00;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t pad;
    uint64_t ptr_scale;
    uint32_t pad2[2];
};

struct ka_add_rms_norm_mul_q8_1 {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_add_out;
    uint64_t ptr_w;
    uint64_t ptr_norm_out;
    uint32_t ne00;
    float    eps;
    float    inv_ne00;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t pad;
    uint64_t ptr_scale;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint32_t pad2[2];
};

struct ka_rms_add_rms_q8_1 {
    uint64_t ptr_x;
    uint64_t ptr_w1;
    uint64_t ptr_res;
    uint64_t ptr_add_out;
    uint64_t ptr_w2;
    uint64_t ptr_norm2;
    uint64_t ptr_scale;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint32_t ne00;
    float    eps1;
    float    eps2;
    float    inv_ne00;
    uint32_t pad[2];
};

struct ka_glu_q8_1 {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint32_t nc;
    uint32_t op_id;
    uint32_t nb1_a;
    uint32_t nb1_b;
    uint32_t nb1_c;
    uint32_t pad;
};

struct ka_soft_max {
    uint64_t ptr_src;
    uint64_t ptr_mask;
    uint64_t ptr_dst;
    uint64_t ptr_sink;
    uint32_t ne00;
    float    scale;
    float    slope;
    uint32_t flags;
    uint32_t src_nb1;
    uint32_t mask_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t mask_nb2;
    uint32_t dst_nb2;
    uint32_t sink_nb0;
    uint32_t pad;
};

struct ka_get_rows {
    uint64_t ptr_src;
    uint64_t ptr_idx;
    uint64_t ptr_dst;
    uint32_t ne00;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t idx_nb0;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t idx_nb1;
    uint32_t pad;
    uint64_t ptr_lut;
};

struct ka_add_n {
    uint64_t ptr_in[8];
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t count;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t pad[2];
};

struct ka_concat {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_d;
    uint32_t ne0;
    uint32_t split;
    uint32_t dim;
    uint32_t a_nb0;
    uint32_t a_nb1;
    uint32_t a_nb2;
    uint32_t b_nb0;
    uint32_t b_nb1;
    uint32_t b_nb2;
    uint32_t d_nb0;
    uint32_t d_nb1;
    uint32_t d_nb2;
    uint32_t pad[2];
};

struct ka_concat_flat {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_d;
    uint32_t total_x;
    uint32_t ne0;
    float    inv_ne0;
    uint32_t split;
    uint32_t dim;
    uint32_t a_nb0;
    uint32_t a_nb1;
    uint32_t a_nb2;
    uint32_t b_nb0;
    uint32_t b_nb1;
    uint32_t b_nb2;
    uint32_t d_nb0;
    uint32_t d_nb1;
    uint32_t d_nb2;
};

struct ka_cpy_transpose2d {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t s_nb0;
    uint32_t s_nb2;
    uint32_t d_nb1;
    uint32_t d_nb2;
    uint32_t pad[2];
};

struct ka_moe_group {
    uint64_t ptr_ids;
    uint64_t ptr_tiles;
    uint32_t ids_nb0;
    uint32_t ids_nb1;
    uint32_t n_used;
    uint32_t n_tok;
    uint32_t n_mats;
    uint32_t max_tiles;
    uint32_t n_used_mul;
    uint32_t total_pairs;
    uint32_t pad[4];
};

struct ka_mul_mat_id_grp8 {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint64_t ptr_c;
    uint64_t ptr_tiles;
    uint32_t k;
    uint32_t m;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t b_ne1;
    uint32_t b_has_slot;
    uint32_t pad[2];
};

struct ka_mul_mat_id_wmma32 {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint64_t ptr_tiles;
    uint32_t k_blks;
    uint32_t m;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t b_has_slot;
    uint32_t bias_nb1;
    uint64_t ptr_bias;
    uint64_t ptr_scale;
    uint32_t scale_nb;
    uint32_t pad;
};

struct ka_mul_mat_id_f32 {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint64_t ptr_ids;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t m;
    uint32_t ids_nb0;
    uint32_t ids_nb1;
    uint64_t ptr_scale;
    uint32_t scale_nb1;
    uint32_t scale_nb2;
    uint32_t pad[2];
};

struct ka_set_rows {
    uint64_t ptr_src;
    uint64_t ptr_idx;
    uint64_t ptr_dst;
    uint32_t ne00;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t idx_nb0;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t idx_nb1;
    uint32_t pad[3];
};

struct ka_rope {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint64_t ptr_pos;
    uint64_t ptr_ff;
    uint32_t ne0;
    uint32_t n_dims;
    uint32_t n_offs;
    uint32_t flags;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    float    freq_scale;
    float    log2_th_scale;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pos_nb0;
    uint32_t pad;
    float    ext_factor;
    float    mscale_eff;
    float    corr_low;
    float    inv_corr_span;
};

struct ka_mrope {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint64_t ptr_pos;
    uint64_t ptr_ff;
    uint32_t ne0;
    uint32_t n_dims;
    uint32_t n_offs;
    uint32_t flags;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    float    freq_scale;
    float    log2_th_scale;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pos_nb0;
    uint32_t pos_plane_bytes;
    uint32_t sec0;
    uint32_t sec1;
    uint32_t sec2;
    uint32_t sect_dims;
};

struct ka_rope_fused {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint64_t ptr_pos;
    uint64_t ptr_ff;
    uint64_t ptr_w;
    uint64_t ptr_idx;
    uint32_t ne0;
    uint32_t n_dims;
    uint32_t n_offs;
    uint32_t flags;
    uint32_t src_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t pos_nb0;
    uint32_t idx_or_plane;
    float    freq_scale;
    float    log2_th_scale;
    float    eps;
    float    inv_ne0;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    uint32_t mrope_idx_nb0;
    uint32_t pad;
};

struct ka_ssm_conv {
    uint64_t ptr_src;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint32_t d_conv;
    uint32_t d_inner;
    uint32_t src_nb1;
    uint32_t src_nb2;
    uint32_t w_nb1;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t n_t;
    uint32_t pad[2];
};

struct ka_transpose {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t src_nb0;
    uint32_t src_nb2;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t pad[2];
};

struct ka_fwht {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n_el;
    float    scale;
    uint32_t n_rows;
    uint32_t pad;
};

struct ka_fwht_set_rows {
    uint64_t ptr_src;
    uint64_t ptr_idx;
    uint64_t ptr_dst;
    uint32_t n_el;
    float    scale;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t idx_nb0;
    uint32_t pad;
};

struct ka_gdn {
    uint64_t ptr_q;
    uint64_t ptr_k;
    uint64_t ptr_v;
    uint64_t ptr_g;
    uint64_t ptr_beta;
    uint64_t ptr_state_in;
    uint64_t ptr_attn_out;
    uint64_t ptr_state_out;
    uint32_t n_tokens;
    uint32_t H;
    uint32_t H_q;
    uint32_t H_k;
    uint32_t nbq1;
    uint32_t nbq2;
    uint32_t nbk1;
    uint32_t nbk2;
    uint32_t nbv1;
    uint32_t nbv2;
    uint32_t nbg1;
    uint32_t nbg2;
    uint32_t nbb1;
    uint32_t nbb2;
    uint32_t flags_sv;
    float    scale;
};

struct ka_swiglu {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t n;
    uint32_t pad;
};

struct ka_glu {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t nc;
    uint32_t nb_a1;
    uint32_t nb_b1;
    uint32_t nb_c1;
    float    alpha;
    float    limit;
};

struct ka_pad {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t d_ne0;
    uint32_t s_ne0;
    uint32_t lp0;
    uint32_t s_ne1;
    uint32_t lp1;
    uint32_t s_ne2;
    uint32_t lp2;
    uint32_t src_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t zero_plane;
};

struct ka_mul_mat_id_scale {
    uint64_t ptr_dst;
    uint64_t ptr_scale;
    uint64_t ptr_ids;
    uint32_t ne0;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t ids_nb0;
    uint32_t ids_nb1;
    uint32_t s_nb0;
    uint32_t s_exp_nb;
    uint32_t pad[3];
};

struct ka_fill {
    uint64_t ptr_dst;
    uint32_t n;
    float    val;
    uint32_t pad[4];
};

struct ka_flash_attn {
    uint64_t ptr_q;
    uint64_t ptr_k;
    uint64_t ptr_v;
    uint64_t ptr_mask;
    uint64_t ptr_sinks;
    uint64_t ptr_dst;
    uint32_t dk;
    uint32_t dv;
    uint32_t nq;
    uint32_t nkv;
    uint32_t hq;
    uint32_t rk2;
    uint32_t rv2;
    uint32_t rk3;
    uint32_t rv3;
    uint32_t hm;
    uint32_t bm;
    uint32_t flags;
    float    scale;
    float    logit_softcap;
    float    alibi_k0;
    float    alibi_k1;
    uint32_t n_head_log2;
    uint32_t q_nb1;
    uint32_t q_nb2;
    uint32_t q_nb3;
    uint32_t k_nb1;
    uint32_t k_nb2;
    uint32_t k_nb3;
    uint32_t v_nb1;
    uint32_t v_nb2;
    uint32_t v_nb3;
    uint32_t m_nb1;
    uint32_t m_nb2;
    uint32_t m_nb3;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t dst_nb3;
    uint32_t n_splits;
    uint32_t split_kv;
    uint32_t partial_bytes;
    uint32_t pad;
    uint64_t ptr_bias_tbl;
    uint64_t ptr_bias_idx;
    uint32_t bt_nb1;
    uint32_t bt_nb2;
    uint32_t bi_nb1;
    uint32_t pad2;
};

struct ka_flash_attn_reduce {
    uint64_t ptr_partials;
    uint64_t ptr_sinks;
    uint64_t ptr_dst;
    uint32_t dv;
    uint32_t nq;
    uint32_t hq;
    uint32_t n_splits;
    uint32_t partial_bytes;
    uint32_t flags;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t dst_nb3;
    uint32_t pad;
};

struct ka_fa_sparse_compact {
    uint64_t ptr_mask;
    uint64_t ptr_idx;
    uint32_t nkv;
    uint32_t n_kv_max;
    uint32_t nq;
    uint32_t hm;
    uint32_t m_nb1;
    uint32_t m_nb2;
    uint32_t m_nb3;
    uint32_t pad;
};

struct ka_fa_top_k_to_idx {
    uint64_t ptr_mask;
    uint64_t ptr_topk;
    uint64_t ptr_score;
    uint64_t ptr_blocks;
    uint64_t ptr_extra;
    uint64_t ptr_idx;
    uint32_t n_kv;
    uint32_t n_top;
    uint32_t n_blk;
    uint32_t n_pick;
    uint32_t n_extra;
    uint32_t n_kv_max;
    uint32_t nq;
    uint32_t hm;
    uint32_t mask_nb1;
    uint32_t mask_nb2;
    uint32_t mask_nb3;
    uint32_t keep_all_finite;
    uint32_t topk_nb0;
    uint32_t topk_nb1;
    uint32_t topk_nb2;
    uint32_t topk_nb3;
    uint32_t score_nb0;
    uint32_t score_nb1;
    uint32_t score_nb2;
    uint32_t score_nb3;
    uint32_t blk_nb0;
    uint32_t blk_nb1;
    uint32_t extra_nb0;
    uint32_t extra_nb1;
    uint32_t extra_nb2;
    uint32_t extra_nb3;
    uint32_t pad[2];
};

struct ka_clamp {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n;
    uint32_t src_nb0;
    uint32_t dst_nb0;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    float    min_val;
    float    max_val;
    uint32_t pad[3];
};

struct ka_repeat {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t dst_ne0;
    uint32_t s_ne0;
    uint32_t recip0;
    uint32_t s_ne1;
    uint32_t recip1;
    uint32_t s_ne2;
    uint32_t recip2;
    uint32_t src_nb0;
    uint32_t src_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb0;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t pad[3];
};

struct ka_sum_rows {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t src_nb0;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    float    scale;
    uint32_t pad;
};

struct ka_sum_all {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t ne3;
    uint32_t nb0;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t nb3;
    uint32_t dtype;
    uint32_t pad[3];
};

struct ka_argmax {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne00;
    uint32_t src_nb1;
    uint32_t dst_nb0;
    uint32_t pad;
};

struct ka_scale_silu_q8_1 {
    uint64_t ptr_src;
    uint64_t ptr_scale;
    uint64_t ptr_silu;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    float    scale_val;
    uint32_t n_scale;
    uint32_t n_silu;
    uint32_t nb_src1;
    uint32_t nb_sc1;
    uint32_t nb_si1;
};

struct ka_count_equal {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t ne3;
    uint32_t a_nb0;
    uint32_t a_nb1;
    uint32_t a_nb2;
    uint32_t a_nb3;
    uint32_t b_nb0;
    uint32_t b_nb1;
    uint32_t b_nb2;
    uint32_t b_nb3;
    uint32_t pad[2];
};

struct ka_top_k_mask {
    uint64_t ptr_mask;
    uint64_t ptr_topk;
    uint64_t ptr_score;
    uint64_t ptr_blocks;
    uint64_t ptr_extra;
    uint64_t ptr_dst;
    uint32_t n_kv;
    uint32_t n_top;
    uint32_t n_blk;
    uint32_t n_pick;
    uint32_t n_extra;
    uint32_t is_f16;
    uint32_t mask_nb1;
    uint32_t mask_nb2;
    uint32_t mask_nb3;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t dst_nb3;
    uint32_t topk_nb0;
    uint32_t topk_nb1;
    uint32_t topk_nb2;
    uint32_t topk_nb3;
    uint32_t score_nb0;
    uint32_t score_nb1;
    uint32_t score_nb2;
    uint32_t score_nb3;
    uint32_t blk_nb0;
    uint32_t blk_nb1;
    uint32_t extra_nb0;
    uint32_t extra_nb1;
    uint32_t extra_nb2;
    uint32_t extra_nb3;
    uint32_t pad[2];
};

struct ka_diag {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t N;
    uint32_t i1_base;
    uint32_t is_b16;
    uint32_t src_nb2;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t pad[2];
};

struct ka_roll {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t r0;
    uint32_t r1;
    uint32_t r2;
    uint32_t src_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t pad[2];
};

struct ka_out_prod {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t M;
    uint32_t K;
    uint32_t a_nb1;
    uint32_t b_nb0;
    uint32_t b_nb1;
    uint32_t c_nb1;
    uint32_t flags;
    uint32_t pad[3];
};

struct ka_ssm_scan {
    uint64_t ptr_s0;
    uint64_t ptr_x;
    uint64_t ptr_dt;
    uint64_t ptr_A;
    uint64_t ptr_B;
    uint64_t ptr_C;
    uint64_t ptr_ids;
    uint64_t ptr_y;
    uint64_t ptr_s_dst;
    uint32_t d_state;
    uint32_t dim;
    uint32_t nh;
    uint32_t nt;
    uint32_t ns;
    uint32_t K;
    uint32_t is_mamba2;
    uint32_t nh_per_ng;
    uint32_t mul_hpg;
    uint32_t s_nb1;
    uint32_t s_nb2;
    uint32_t s_nb3;
    uint32_t x_nb1;
    uint32_t x_nb2;
    uint32_t x_nb3;
    uint32_t dt_nb1;
    uint32_t dt_nb2;
    uint32_t A_nb1;
    uint32_t B_nb1;
    uint32_t B_nb2;
    uint32_t B_nb3;
    uint32_t C_nb1;
    uint32_t C_nb2;
    uint32_t C_nb3;
    uint32_t ids_nb0;
    uint32_t y_nb2;
    uint32_t y_nb3;
    uint32_t pad[3];
};

struct ka_tri {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t ttype;
    uint32_t is_b16;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t i1_base;
    uint32_t pad[2];
};

struct ka_cumsum {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pad[3];
};

struct ka_solve_tri {
    uint64_t ptr_A;
    uint64_t ptr_B;
    uint64_t ptr_X;
    uint32_t n;
    uint32_t k;
    uint32_t A_nb1;
    uint32_t A_nb2;
    uint32_t A_nb3;
    uint32_t B_nb1;
    uint32_t B_nb2;
    uint32_t B_nb3;
    uint32_t X_nb1;
    uint32_t X_nb2;
    uint32_t X_nb3;
    uint32_t pad[3];
};

struct ka_gdn_ext {
    uint64_t ptr_q;
    uint64_t ptr_k;
    uint64_t ptr_v;
    uint64_t ptr_g;
    uint64_t ptr_beta;
    uint64_t ptr_state_in;
    uint64_t ptr_attn_out;
    uint64_t ptr_state_out;
    uint64_t ptr_pk;
    uint64_t ptr_pv;
    uint64_t ptr_pgb;
    uint64_t ptr_n_rep;
    uint64_t snap_stride;
    uint32_t n_tokens;
    uint32_t H;
    uint32_t H_q;
    uint32_t H_k;
    uint32_t nbq1;
    uint32_t nbq2;
    uint32_t nbk1;
    uint32_t nbk2;
    uint32_t nbv1;
    uint32_t nbv2;
    uint32_t nbg1;
    uint32_t nbg2;
    uint32_t nbb1;
    uint32_t nbb2;
    uint32_t flags_sv;
    float    scale;
    uint32_t K;
    uint32_t n_pend;
    uint32_t keep;
    uint32_t pk_nb1;
    uint32_t pk_nb2;
    uint32_t pv_nb1;
    uint32_t pv_nb2;
    uint32_t pgb_nb1;
    uint32_t pgb_nb2;
    uint32_t pad;
};

struct ka_rwkv_wkv6 {
    uint64_t ptr_k;
    uint64_t ptr_v;
    uint64_t ptr_r;
    uint64_t ptr_tf;
    uint64_t ptr_td;
    uint64_t ptr_state_in;
    uint64_t ptr_dst;
    uint64_t ptr_state_out;
    uint32_t S;
    uint32_t C_bytes;
    uint32_t T_seq;
    uint32_t seq_tok_bytes;
    uint32_t seq_st_bytes;
    uint32_t pad[3];
};

struct ka_gla {
    uint64_t ptr_k;
    uint64_t ptr_v;
    uint64_t ptr_q;
    uint64_t ptr_g;
    uint64_t ptr_state_in;
    uint64_t ptr_dst;
    uint64_t ptr_state_out;
    uint32_t S;
    uint32_t C_bytes;
    uint32_t T_seq;
    uint32_t seq_tok_bytes;
    uint32_t seq_st_bytes;
    float    scale;
};

struct ka_rwkv_wkv7 {
    uint64_t ptr_r;
    uint64_t ptr_w;
    uint64_t ptr_k;
    uint64_t ptr_v;
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_state_in;
    uint64_t ptr_dst;
    uint64_t ptr_state_out;
    uint32_t S;
    uint32_t C_bytes;
    uint32_t T_seq;
    uint32_t seq_tok_bytes;
    uint32_t seq_st_bytes;
    uint32_t pad;
};

struct ka_dsv4_hc_comb {
    uint64_t ptr_mixes;
    uint64_t ptr_scale;
    uint64_t ptr_base;
    uint64_t ptr_dst;
    uint32_t n_tokens;
    uint32_t n_iter;
    float    eps;
    uint32_t nbm0;
    uint32_t nbm1;
    uint32_t nbs0;
    uint32_t nbb0;
    uint32_t nbd0;
    uint32_t nbd1;
    uint32_t nbd2;
    uint32_t pad[2];
};

struct ka_dsv4_hc_pre {
    uint64_t ptr_x;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint32_t n_embd;
    uint32_t hc;
    float    scale;
    uint32_t gated;
    uint32_t nbx0;
    uint32_t nbx1;
    uint32_t nbx2;
    uint32_t nbw0;
    uint32_t nbw1;
    uint32_t nbw2;
    uint32_t nbd0;
    uint32_t nbd1;
    uint32_t pad[2];
};

struct ka_dsv4_hc_post {
    uint64_t ptr_x;
    uint64_t ptr_res;
    uint64_t ptr_post;
    uint64_t ptr_comb;
    uint64_t ptr_dst;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t nbx0;
    uint32_t nbx1;
    uint32_t nbr0;
    uint32_t nbr1;
    uint32_t nbr2;
    uint32_t nbp0;
    uint32_t nbp1;
    uint32_t nbc0;
    uint32_t nbc1;
    uint32_t nbc2;
    uint32_t nbd0;
    uint32_t nbd1;
    uint32_t nbd2;
    float    post_sc;
    uint32_t flags;
    uint32_t pad0;
};

struct ka_lightning_indexer {
    uint64_t ptr_q;
    uint64_t ptr_k;
    uint64_t ptr_w;
    uint64_t ptr_m;
    uint64_t ptr_dst;
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t k_type;
    uint32_t m_s_mod;
    uint32_t nbq1;
    uint32_t nbq2;
    uint32_t nbq3;
    uint32_t nbk2;
    uint32_t nbk3;
    uint32_t nbw1;
    uint32_t nbw3;
    uint32_t nbm1;
    uint32_t nbm3;
    uint32_t nbd1;
    uint32_t nbd3;
    uint32_t n_kv;
    uint32_t n_tokens;
    uint32_t pad0;
    uint64_t ptr_ids;
    uint32_t n_k_rows;
    uint32_t pad1;
};

struct ka_im2col {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t col_size;
    uint32_t OW;
    uint32_t iow_base;
    uint32_t flags;
    uint32_t KW;
    uint32_t KH;
    uint32_t KD;
    uint32_t IW;
    uint32_t IH;
    uint32_t ID;
    float    inv_KW;
    float    inv_KH;
    float    inv_KD;
    int32_t  s0;
    int32_t  s1;
    int32_t  p0;
    int32_t  p1;
    int32_t  d0;
    int32_t  d1;
    int32_t  d2;
    int32_t  iod_s2_m_p2;
    uint32_t nb_w;
    uint32_t nb_h;
    uint32_t nb_d;
    uint32_t nb_ic;
    uint32_t pad[3];
};

struct ka_im2col_1d_flat {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t total_x;
    uint32_t KW;
    float    inv_KW;
    uint32_t IW;
    int32_t  s0;
    int32_t  p0;
    int32_t  d0;
    uint32_t OW;
    uint32_t nb_w;
    uint32_t nb_n;
    uint32_t flags;
    uint32_t pad0;
};

struct ka_col2im_1d {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t T_out;
    uint32_t T_in;
    uint32_t K;
    uint32_t K_OC;
    uint32_t s0;
    int32_t  p0;
    float    inv_s0;
    uint32_t elem_type;
    uint32_t oc_base;
    uint32_t pad[3];
};

struct ka_conv_nd {
    uint64_t ptr_knl;
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t dst_w;
    uint32_t oc_base;
    uint32_t IC;
    uint32_t KW;
    uint32_t KH;
    uint32_t KD;
    uint32_t IW;
    uint32_t IH;
    uint32_t ID;
    uint32_t knl_f16;
    int32_t  s0;
    int32_t  s1;
    int32_t  p0;
    int32_t  p1;
    int32_t  d0;
    int32_t  d1;
    int32_t  d2;
    int32_t  dz_s2_m_p2;
    uint32_t nbs_w;
    uint32_t nbs_h;
    uint32_t nbs_d;
    uint32_t nbs_ic;
    uint32_t nbk_w;
    uint32_t nbk_h;
    uint32_t nbk_d;
    uint32_t nbk_ic;
    uint32_t nbk_oc;
    uint32_t nbd_w;
    uint32_t nbd_h;
    uint32_t nbd_oc;
};

struct ka_conv_2d_dw {
    uint64_t ptr_knl;
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t dst_w;
    uint32_t c_base;
    uint32_t KW;
    uint32_t KH;
    uint32_t IW;
    uint32_t IH;
    uint32_t knl_f16;
    int32_t  s0;
    int32_t  s1;
    int32_t  p0;
    int32_t  p1;
    int32_t  d0;
    int32_t  d1;
    uint32_t nbs0;
    uint32_t nbs1;
    uint32_t nbs2;
    uint32_t nbk0;
    uint32_t nbk1;
    uint32_t nbk3;
    uint32_t nbd0;
    uint32_t nbd1;
    uint32_t nbd2;
};

struct ka_conv_transpose_nd {
    uint64_t ptr_knl;
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t Dw;
    uint32_t oc_base;
    uint32_t Sw;
    uint32_t Sh;
    uint32_t Kw;
    uint32_t Kh;
    uint32_t Cin;
    uint32_t stride;
    float    inv_str;
    uint32_t knl_f16;
    uint32_t nb00;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb03;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nbd1;
    uint32_t nbd2;
    uint32_t pad[4];
};

struct ka_pool_nd {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t OW;
    uint32_t IW;
    uint32_t IH;
    uint32_t k0;
    uint32_t k1;
    int32_t  s0;
    int32_t  s1;
    int32_t  p0;
    int32_t  p1;
    uint32_t op_mode;
    uint32_t src_f16;
    uint32_t div_by_count;
    float    inv_ka;
    uint32_t nbs1;
    uint32_t nbs_plane;
    uint32_t nbd1;
    uint32_t nbd_plane;
    uint32_t pad[3];
};

struct ka_group_norm {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t c_per_g;
    float    eps;
    float    inv_ne0;
    float    inv_ne1;
    uint32_t nbs1;
    uint32_t nbs2;
    uint32_t nbs3;
    uint32_t nbd1;
    uint32_t nbd2;
    uint32_t nbd3;
    uint32_t pad[7];
};

struct ka_upscale {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t ne00;
    uint32_t ne01;
    uint32_t ne02;
    uint32_t i2_base;
    uint32_t mode_id;
    float    sf0;
    float    sf1;
    float    sf2;
    float    pixel_offset;
    float    support0;
    float    support1;
    float    invscale0;
    float    invscale1;
    uint32_t nb00;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nbd0;
    uint32_t nbd1;
    uint32_t nbd2;
    uint32_t pad[4];
};

struct ka_pad_reflect_1d {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t ne00;
    uint32_t p0;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nbd1;
    uint32_t nbd2;
    uint32_t pad[5];
};

struct ka_timestep_embedding {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t half;
    uint32_t is_odd;
    float    neg_log_s;
    uint32_t nbd1;
    uint32_t pad[4];
};

struct ka_rope_ext {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint64_t ptr_pos;
    uint64_t ptr_ff;
    uint32_t ne0;
    uint32_t n_dims;
    uint32_t n_offs;
    uint32_t mode_id;
    uint32_t elem_type;
    uint32_t flags;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pos_nb0;
    uint32_t pos_plane_bytes;
    uint32_t sec0;
    uint32_t sec1;
    uint32_t sec2;
    uint32_t sect_dims;
    float    freq_scale;
    float    log2_th_scale;
    float    ext_factor;
    float    corr_low;
    float    inv_corr_span;
    float    mscale_eff;
    uint32_t pad[2];
};

struct ka_get_rows_back {
    uint64_t ptr_src0;
    uint64_t ptr_ids;
    uint64_t ptr_dst;
    uint32_t nc;
    uint32_t nr;
    uint32_t r_base;
    uint32_t src_f16;
    uint32_t nbs1;
    uint32_t nbd1;
    uint32_t pad[4];
};

struct ka_repeat_back {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t nr0;
    uint32_t nr1;
    uint32_t nr2;
    uint32_t nr3;
    uint32_t step0;
    uint32_t step1;
    uint32_t step2;
    uint32_t step3;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nbd1;
    uint32_t nbd2;
    uint32_t pad[7];
};

struct ka_silu_back {
    uint64_t ptr_grad;
    uint64_t ptr_x;
    uint64_t ptr_dst;
    uint32_t nc;
    uint32_t is_f16;
    uint32_t nb_grad1;
    uint32_t nb_x1;
    uint32_t nb_dst1;
    uint32_t pad[5];
};

struct ka_rms_norm_back {
    uint64_t ptr_dz;
    uint64_t ptr_x;
    uint64_t ptr_dx;
    uint32_t ne0;
    float    eps;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nbd1;
    uint32_t nbd2;
    uint32_t pad[6];
};

struct ka_soft_max_back {
    uint64_t ptr_dy;
    uint64_t ptr_y;
    uint64_t ptr_dx;
    uint32_t nc;
    float    scale;
    uint32_t nb_row;
    uint32_t pad[3];
};

struct ka_ce_loss_row {
    uint64_t ptr_s0;
    uint64_t ptr_s1;
    uint64_t ptr_out;
    uint32_t nc;
    float    neg_inv_nr;
    uint32_t nbs0_1;
    uint32_t nbs1_1;
    uint32_t pad[6];
};

struct ka_ce_loss_back {
    uint64_t ptr_grad;
    uint64_t ptr_s0;
    uint64_t ptr_s1;
    uint64_t ptr_ds0;
    uint32_t nc;
    float    inv_nr;
    uint32_t nb_row;
    uint32_t pad[5];
};

struct ka_opt_adamw {
    uint64_t ptr_w;
    uint64_t ptr_g;
    uint64_t ptr_m;
    uint64_t ptr_v;
    uint64_t ptr_params;
    uint32_t ne0;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t pad[3];
};

struct ka_opt_sgd {
    uint64_t ptr_w;
    uint64_t ptr_g;
    uint64_t ptr_params;
    uint32_t ne0;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t pad[3];
};

struct ka_add_id {
    uint64_t ptr_src0;
    uint64_t ptr_src1;
    uint64_t ptr_ids;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t s0_nb1;
    uint32_t s0_nb2;
    uint32_t s1_nb1;
    uint32_t ids_nb0;
    uint32_t ids_nb1;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
};

struct ka_argsort {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t n_pad;
    uint32_t order_xor;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pad[5];
};

struct ka_argsort_local4096 {
    uint64_t ptr_src;
    uint64_t ptr_keys;
    uint64_t ptr_idxs;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t order_xor;
    uint32_t k_global;
    uint32_t flags;
    uint32_t pad[4];
};

struct ka_argsort_step {
    uint64_t ptr_keys;
    uint64_t ptr_idxs;
    uint32_t half_n;
    uint32_t k_global;
    uint32_t j_step;
    uint32_t pad;
};

struct ka_arange {
    uint64_t ptr_dst;
    uint32_t n;
    float    start;
    float    step;
    uint32_t pad[3];
};

struct ka_top_k {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t k;
    uint32_t n_chunks;
    uint32_t src_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t pad[5];
};

struct ka_top_k_mwg {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint64_t ptr_hist;
    uint64_t ptr_meta;
    uint64_t ptr_cand;
    uint32_t ne0;
    uint32_t k;
    uint32_t n_wg;
    uint32_t chunk;
    uint32_t pad[2];
};

struct ka_binop_4d {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t n_elem;
    uint32_t flags;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t mul_ne0;
    uint32_t mul_ne1;
    uint32_t mul_ne2;
    uint32_t ne10;
    uint32_t mul_ne10;
    uint32_t ne11;
    uint32_t mul_ne11;
    uint32_t ne12;
    uint32_t mul_ne12;
    uint32_t ne13;
    uint32_t mul_ne13;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t a_nb0, a_nb1, a_nb2, a_nb3;
    uint32_t b_nb0, b_nb1, b_nb2, b_nb3;
    uint32_t c_nb0, c_nb1, c_nb2, c_nb3;
};

struct ka_mul_mat_id {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t ids_nb0;
    uint32_t m;
    uint32_t ids_nb1;
    uint64_t ptr_ids;
    uint32_t pad[2];
};

struct ka_mul_mat_id_q8_1 {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint64_t ptr_c;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t ids_nb0;
    uint32_t m;
    uint32_t b_ne1;
    uint64_t ptr_ids;
    uint32_t ids_nb1;
    uint32_t b_col_stride;
    uint64_t ptr_bias;
    uint32_t bias_nb1;
    uint32_t pad_bias;
    uint64_t ptr_lut;
};

/* ========================================================================= */
/* Internal backend state                                                    */
/* ========================================================================= */

#define SPASM_DMA_STAGING_BYTES (4u * 1024u * 1024u)

struct spasm_ggml_device_ctx {
    spasm_ctx    * ctx;
    spasm_device * dev;
    spasm_queue  * dma_queue;
    spasm_buffer * dma_staging;
    spasm_kernel * k_dma_copy;
    spasm_buffer * iq_lut_buf;
    uint64_t       iq_lut_va;
    uint32_t       spasm_dev_idx;
    uint32_t       cu_count;
    spasm_arch     arch;
    uint64_t       vram_total;
    int            op_offload_min_batch_size;
    char           name[32];
    char           host_name[40];
    char           description[128];
    char           pci_bus_id[32];
    struct ggml_backend_buffer_type buft;
    struct ggml_backend_buffer_type host_buft;
};

struct spasm_ggml_buffer_ctx {
    struct spasm_ggml_device_ctx * dev_ctx;
    spasm_buffer * buf;
    uint64_t       gpu_va;
    size_t         size;
};

struct spasm_ggml_host_buffer_ctx {
    struct spasm_ggml_device_ctx * dev_ctx;
    spasm_buffer * buf;
    void         * host_ptr;
    uint64_t       gpu_va;
    size_t         size;
};

struct spasm_ggml_event_ctx {
    spasm_event * ev;
    struct spasm_ggml_backend_ctx * last_bctx;
};

struct spasm_ref_slot {
    const struct ggml_tensor * ptr;
    uint32_t count;
    uint32_t epoch;
};

#define SPASM_ASYNC_STAGING_BYTES (4u * 1024u * 1024u)
#define SPASM_DEFERRED_GET_MAX    64u

struct spasm_deferred_get {
    void       * dst;
    const void * src;
    size_t       size;
    size_t       n_copies;
    size_t       stride_dst;
    size_t       stride_src;
};

struct spasm_ggml_backend_ctx {
    struct spasm_ggml_device_ctx * dev_ctx;
    spasm_queue  * queue;
    bool           has_wmma_mm;
    bool           has_wmma_rdna4;
    uint32_t       pending_dispatches;
    uint32_t       concurrent_dispatches;
    bool           next_no_barrier;
    bool           batch_doorbell;

    spasm_event  * ev_compute_done;
    spasm_event  * ev_dma_done;
    spasm_buffer * async_staging;
    uint8_t      * async_staging_ptr;
    uint64_t       async_staging_va;
    size_t         async_staging_cursor;
    bool           dma_pending;
    struct spasm_deferred_get deferred_gets[SPASM_DEFERRED_GET_MAX];
    uint32_t       n_deferred_gets;

    spasm_buffer * q8_1_scratch;
    uint64_t       q8_1_scratch_va;
    size_t         q8_1_scratch_size;
    spasm_buffer * q8_1_glu_scratch;
    uint64_t       q8_1_glu_scratch_va;
    size_t         q8_1_glu_scratch_size;
    spasm_buffer * src1_f32_scratch;
    uint64_t       src1_f32_scratch_va;
    size_t         src1_f32_scratch_size;
    bool           q8_1_valid;
    uint64_t       q8_1_src_lo;
    uint64_t       q8_1_src_hi;
    uint32_t       q8_1_k;
    uint32_t       q8_1_n;
    uint32_t       q8_1_ne12;
    uint32_t       q8_1_nb11;
    uint32_t       q8_1_nb12;

    bool           q8_1_glu_valid;
    uint64_t       q8_1_glu_src_lo;
    uint64_t       q8_1_glu_src_hi;
    uint32_t       q8_1_glu_k;
    uint32_t       q8_1_glu_n;
    uint32_t       q8_1_glu_ne12;
    uint32_t       q8_1_glu_nb11;
    uint32_t       q8_1_glu_nb12;

    bool           moe_tiles_valid;
    uint64_t       moe_tiles_ids_lo;
    uint64_t       moe_tiles_ids_hi;
    uint32_t       moe_tiles_ids_nb0;
    uint32_t       moe_tiles_ids_nb1;
    uint32_t       moe_tiles_n_used;
    uint32_t       moe_tiles_n_tok;
    uint32_t       moe_tiles_n_mats;
    uint32_t       moe_tiles_cols;
    uint32_t       moe_tiles_max_tiles;
    uint64_t       moe_tiles_ptr;

    spasm_kernel * k_quantize_q8_1;
    spasm_kernel * k_mul_mat_f32;
    spasm_kernel * k_mul_mat_f32_vec4;
    spasm_kernel * k_mul_mat_f32_sk;
    spasm_kernel * k_mul_mat_f32_tile;
    spasm_kernel * k_mul_mat_f32_small_k;
    spasm_kernel * k_mul_mat_f16;
    spasm_kernel * k_mul_mat_f16_vec;
    spasm_kernel * k_mul_mat_f16_wmma;
    spasm_kernel * k_mul_mat_f16_wmma_lg;
    spasm_kernel * k_mul_mat_q8_0;
    spasm_kernel * k_mul_mat_q8_0_vec;
    spasm_kernel * k_mul_mat_q8_0_vec4;
    spasm_kernel * k_mul_mat_q8_0_q8_1;
    spasm_kernel * k_mul_mat_q8_0_wmma;
    spasm_kernel * k_mul_mat_q8_0_wmma_lg;
    spasm_kernel * k_mul_mat_q8_0_wmma_128x64;
    spasm_kernel * k_mul_mat_q8_0_wmma_64x128;
    spasm_kernel * k_mul_mat_q4_0;
    spasm_kernel * k_mul_mat_q4_0_vec4;
    spasm_kernel * k_mul_mat_q4_0_vec8;
    spasm_kernel * k_mul_mat_q4_0_q8_1_v1;
    spasm_kernel * k_mul_mat_q4_0_q8_1;
    spasm_kernel * k_mul_mat_q4_0_wmma;
    spasm_kernel * k_mul_mat_q4_0_wmma_lg;
    spasm_kernel * k_mul_mat_q4_0_wmma_128x64;
    spasm_kernel * k_mul_mat_q4_0_wmma_64x128;
    spasm_kernel * k_mul_mat_q4_1_wmma;
    spasm_kernel * k_mul_mat_q4_1_wmma_lg;
    spasm_kernel * k_mul_mat_q4_1_wmma_128x64;
    spasm_kernel * k_mul_mat_q4_1_wmma_64x128;
    spasm_kernel * k_mul_mat_q4_k_vec;
    spasm_kernel * k_mul_mat_q4_k_vec2;
    spasm_kernel * k_mul_mat_q4_k_q8_1_v1;
    spasm_kernel * k_mul_mat_q4_k_q8_1;
    spasm_kernel * k_mul_mat_q4_k_q8_1_mc;
    spasm_kernel * k_mul_mat_q4_k_wmma;
    spasm_kernel * k_mul_mat_q4_k_wmma_lg;
    spasm_kernel * k_mul_mat_q4_k_wmma_128x64;
    spasm_kernel * k_mul_mat_q4_k_wmma_64x128;
    spasm_kernel * k_mul_mat_q6_k_vec;
    spasm_kernel * k_mul_mat_q6_k_vec2;
    spasm_kernel * k_mul_mat_q6_k_q8_1_v1;
    spasm_kernel * k_mul_mat_q6_k_q8_1;
    spasm_kernel * k_mul_mat_q6_k_wmma;
    spasm_kernel * k_mul_mat_q6_k_wmma_lg;
    spasm_kernel * k_mul_mat_q6_k_wmma_128x64;
    spasm_kernel * k_mul_mat_q6_k_wmma_64x128;
    spasm_kernel * k_add_f32;
    spasm_kernel * k_weighted_sum_f32;
    spasm_kernel * k_unary_mul_f32;
    spasm_kernel * k_gdn_gate_f32;
    spasm_kernel * k_topk_moe_f32;
    spasm_kernel * k_mul_f32;
    spasm_kernel * k_scale_f32;
    spasm_kernel * k_silu_f32;
    spasm_kernel * k_sigmoid_f32;
    spasm_kernel * k_softplus_f32;
    spasm_kernel * k_cpy_f32_f32;
    spasm_kernel * k_cpy_f32_vec;
    spasm_kernel * k_transpose_f32;
    spasm_kernel * k_cpy_f32_f16;
    spasm_kernel * k_cpy_f16_f32;
    spasm_kernel * k_cpy_f32_q8_0;
    spasm_kernel * k_cpy_q8_0_f32;
    spasm_kernel * k_cpy_q8_0_f16;
    spasm_kernel * k_cpy_q8_0_q8_0;
    spasm_kernel * k_cpy_b16_b16;
    spasm_kernel * k_cpy_b8_b8;
    spasm_kernel * k_cpy_f32_bf16;
    spasm_kernel * k_cpy_bf16_f32;
    spasm_kernel * k_cpy_f16_bf16;
    spasm_kernel * k_cpy_bf16_f16;
    spasm_kernel * k_cpy_f32_i32;
    spasm_kernel * k_cpy_f32_q4_0;
    spasm_kernel * k_cpy_f32_q4_1;
    spasm_kernel * k_cpy_f32_q5_0;
    spasm_kernel * k_cpy_f32_q5_1;
    spasm_kernel * k_cpy_q4_0_f32;
    spasm_kernel * k_cpy_q4_1_f32;
    spasm_kernel * k_cpy_q5_0_f32;
    spasm_kernel * k_cpy_q5_1_f32;
    spasm_kernel * k_rms_norm_f32;
    spasm_kernel * k_rms_norm_f32_w32;
    spasm_kernel * k_rms_norm_mul_f32;
    spasm_kernel * k_rms_norm_mul_q8_1_rdna35_w64;
    spasm_kernel * k_add_rms_norm_mul_f32;
    spasm_kernel * k_add_rms_norm_mul_q8_1_rdna35_w64;
    spasm_kernel * k_rms_norm_mul_add_rms_norm_mul_q8_1_rdna35_w64;
    spasm_kernel * k_glu_q8_1_rdna35_w64;
    spasm_kernel * k_l2_norm_f32;
    spasm_kernel * k_l2_norm_clip_f32;
    spasm_kernel * k_inkling_conv_f32;
    spasm_kernel * k_inkling_ctrl_f32;
    spasm_kernel * k_situ_f32;
    spasm_kernel * k_norm_f32;
    spasm_kernel * k_unary_ext;
    spasm_kernel * k_glu_ext;
    spasm_kernel * k_soft_max_f32;
    spasm_kernel * k_soft_max_f32_wg256;
    spasm_kernel * k_get_rows_f32;
    spasm_kernel * k_get_rows_f32_vec;
    spasm_kernel * k_get_rows_f16;
    spasm_kernel * k_get_rows_q8_0;
    spasm_kernel * k_get_rows_q4_0;
    spasm_kernel * k_get_rows_q4_k;
    spasm_kernel * k_get_rows_q6_k;
    spasm_kernel * k_set_rows_f32_f16;
    spasm_kernel * k_set_rows_f32_bf16;
    spasm_kernel * k_set_rows_f32_f32;
    spasm_kernel * k_set_rows_f32_q8_0;
    spasm_kernel * k_set_rows_f32_q4_0;
    spasm_kernel * k_set_rows_f32_q4_1;
    spasm_kernel * k_set_rows_f32_q5_0;
    spasm_kernel * k_set_rows_f32_q5_1;
    spasm_kernel * k_swiglu_f32;
    spasm_kernel * k_fill_f32;
    spasm_kernel * k_fill_f16;
    spasm_kernel * k_rope_f32;
    spasm_kernel * k_mrope_f32;
    spasm_kernel * k_ssm_conv_f32;
    spasm_kernel * k_ssm_conv_f32_tiled;
    spasm_kernel * k_gdn_128_f32;
    spasm_kernel * k_gdn_128_prefill_f32;
    spasm_kernel * k_gdn_gen_f32;
    spasm_kernel * k_flash_attn_f16_vec;
    spasm_kernel * k_flash_attn_f16_wmma_128;
    spasm_kernel * k_flash_attn_f16_wmma_256;
    spasm_kernel * k_flash_attn_f16_wmma_512;
    spasm_kernel * k_flash_attn_f16_wmma_576;
    spasm_kernel * k_flash_attn_rdna35_wmma_128;
    spasm_kernel * k_flash_attn_rdna35_wmma_256;
    spasm_kernel * k_flash_attn_rdna35_wmma_512;
    spasm_kernel * k_fa_sparse_compact;
    spasm_kernel * k_fa_top_k_to_idx;
    spasm_kernel * k_flash_attn_rdna35_sparse_wmma_256;
    spasm_kernel * k_flash_attn_rdna35_sparse_wmma_512;
    spasm_kernel * k_flash_attn_f16_rdna35_vec;
    spasm_kernel * k_flash_attn_f16_rdna35_gqa4_vec;
    spasm_kernel * k_flash_attn_f16_rdna35_gqa_wmma_256;
    spasm_kernel * k_flash_attn_rdna35_gqa_wmma_128;
    spasm_kernel * k_flash_attn_f16_rdna35_gqa8_vec;
    spasm_kernel * k_flash_attn_q8_0_rdna35_gqa8_vec;
    spasm_kernel * k_flash_attn_f16_rdna35_gqa6_vec;
    spasm_kernel * k_flash_attn_q8_0_rdna35_gqa6_vec;
    spasm_kernel * k_flash_attn_f16_rdna35_gqa3_vec;
    spasm_kernel * k_flash_attn_q8_0_rdna35_gqa3_vec;
    spasm_kernel * k_flash_attn_f16_rdna35_gqa2_vec;
    spasm_kernel * k_mul_mat_q4_k_rdna35_w64;
    spasm_kernel * k_mul_mat_q4_k_q8_1_rdna35_w64;
    spasm_kernel * k_mul_mat_q4_k_q8_1_mc_rdna35;
    spasm_kernel * k_mul_mat_q5_k_rdna35_w64;
    spasm_kernel * k_mul_mat_q6_k_rdna35_w64;
    spasm_kernel * k_mul_mat_q8_0_rdna35_w64;
    spasm_kernel * k_mul_mat_q8_0_q8_1_rdna35_w64;
    spasm_kernel * k_mul_mat_q8_0_q8_1_smallk_rdna35_w64;
    spasm_kernel * k_scale_silu_q8_1;
    spasm_kernel * k_mul_mat_iq4_xs_rdna35_w64;
    spasm_kernel * k_mul_mat_q2_k_rdna35_w64;
    spasm_kernel * k_mul_mat_f16_rdna35_w64;
    spasm_kernel * k_mul_mat_f32_rdna35_w64;
    spasm_kernel * k_mul_mat_bf16_rdna35_w64;
    spasm_kernel * k_mul_mat_bf16_wmma_16x16_rdna35;
    spasm_kernel * k_mul_mat_q3_k_rdna35_w64;
    spasm_kernel * k_mul_mat_iq4_nl_rdna35_w64;
    spasm_kernel * k_mul_mat_q5_0_rdna35_w64;
    spasm_kernel * k_flash_attn_q8_0_vec;
    spasm_kernel * k_flash_attn_q8_0_wmma_128;
    spasm_kernel * k_flash_attn_q8_0_wmma_256;
    spasm_kernel * k_flash_attn_q8_0_wmma_512;
    spasm_kernel * k_flash_attn_gen_vec;
    spasm_kernel * k_flash_attn_large_d;
    spasm_kernel * k_flash_attn_split_reduce;
    spasm_kernel * k_sub_f32;
    spasm_kernel * k_div_f32;
    spasm_kernel * k_binop_4d;
    spasm_kernel * k_sqrt_f32;
    spasm_kernel * k_clamp_f32;
    spasm_kernel * k_repeat_f32;
    spasm_kernel * k_repeat_b16;
    spasm_kernel * k_sum_rows_f32;
    spasm_kernel * k_add_id_f32;
    spasm_kernel * k_argsort_f32;
    spasm_kernel * k_argsort_bitonic_local4096;
    spasm_kernel * k_argsort_bitonic_step;
    spasm_kernel * k_arange_f32;
    spasm_kernel * k_top_k_stage1;
    spasm_kernel * k_top_k_stage2;
    spasm_kernel * k_top_k_radix_f32;
    spasm_kernel * k_top_k_mwg_hist;
    spasm_kernel * k_top_k_mwg_scan;
    spasm_kernel * k_top_k_mwg_filter;
    spasm_kernel * k_top_k_mwg_finish;
    spasm_kernel * k_sum_all;
    spasm_kernel * k_argmax_f32;
    spasm_kernel * k_count_equal_i32;
    spasm_kernel * k_top_k_mask;
    spasm_kernel * k_diag;
    spasm_kernel * k_roll_f32;
    spasm_kernel * k_out_prod;
    spasm_kernel * k_ssm_scan_f32;
    spasm_kernel * k_tri;
    spasm_kernel * k_cumsum_f32;
    spasm_kernel * k_solve_tri_f32;
    spasm_kernel * k_gdn_ext_f32;
    spasm_kernel * k_gdn_128_ext_f32;
    spasm_kernel * k_rwkv_wkv6_f32;
    spasm_kernel * k_gla_f32;
    spasm_kernel * k_rwkv_wkv7_f32;
    spasm_kernel * k_dsv4_hc_comb_f32;
    spasm_kernel * k_dsv4_hc_pre_f32;
    spasm_kernel * k_dsv4_hc_pre_q8_1_rdna35_w64;
    spasm_kernel * k_dsv4_hc_post_f32;
    spasm_kernel * k_lightning_indexer;
    spasm_kernel * k_lightning_indexer_wmma;
    spasm_kernel * k_lightning_indexer_rdna35_wmma;
    spasm_kernel * k_lightning_indexer_rdna35_vec;
    spasm_kernel * k_im2col;
    spasm_kernel * k_im2col_1d_flat;
    spasm_kernel * k_col2im_1d;
    spasm_kernel * k_conv_nd;
    spasm_kernel * k_conv_2d_dw;
    spasm_kernel * k_conv_transpose_nd;
    spasm_kernel * k_pool_nd;
    spasm_kernel * k_group_norm_f32;
    spasm_kernel * k_upscale_f32;
    spasm_kernel * k_pad_reflect_1d_f32;
    spasm_kernel * k_timestep_embedding_f32;
    spasm_kernel * k_rope_ext;
    spasm_kernel * k_get_rows_back;
    spasm_kernel * k_repeat_back_f32;
    spasm_kernel * k_silu_back;
    spasm_kernel * k_rms_norm_back_f32;
    spasm_kernel * k_soft_max_back_f32;
    spasm_kernel * k_ce_loss_row_f32;
    spasm_kernel * k_ce_loss_back_f32;
    spasm_kernel * k_opt_step_adamw_f32;
    spasm_kernel * k_opt_step_sgd_f32;
    spasm_kernel * k_mul_mat_id_f32;
    spasm_kernel * k_mul_mat_id_f16;
    spasm_kernel * k_mul_mat_id_f16_vec;
    spasm_kernel * k_mul_mat_id_q8_0;
    spasm_kernel * k_mul_mat_id_q8_0_vec4;
    spasm_kernel * k_mul_mat_id_q4_0;
    spasm_kernel * k_mul_mat_id_q4_0_vec8;
    spasm_kernel * k_mul_mat_id_q4_0_q8_1;
    spasm_kernel * k_mul_mat_id_q4_k_vec;
    spasm_kernel * k_mul_mat_id_q4_k_q8_1;
    spasm_kernel * k_mul_mat_id_q6_k_vec;
    spasm_kernel * k_mul_mat_id_q6_k_q8_1;
    spasm_kernel * k_get_rows_bf16;
    spasm_kernel * k_get_rows_q5_k;
    spasm_kernel * k_get_rows_q3_k;
    spasm_kernel * k_get_rows_q2_k;
    spasm_kernel * k_get_rows_iq4_xs;
    spasm_kernel * k_get_rows_mxfp4;
    spasm_kernel * k_mul_mat_bf16;
    spasm_kernel * k_mul_mat_bf16_vec;
    spasm_kernel * k_mul_mat_bf16_wmma;
    spasm_kernel * k_mul_mat_bf16_wmma_lg;
    spasm_kernel * k_mul_mat_q5_k_q8_1;
    spasm_kernel * k_mul_mat_q5_k_q8_1_mc;
    spasm_kernel * k_mul_mat_q5_k_q8_1_v8;
    spasm_kernel * k_mul_mat_q3_k_q8_1;
    spasm_kernel * k_mul_mat_q2_k_q8_1;
    spasm_kernel * k_mul_mat_iq4_xs_q8_1;
    spasm_kernel * k_mul_mat_iq4_xs_q8_1_mc;
    spasm_kernel * k_mul_mat_iq4_xs_q8_1_v8;
    spasm_kernel * k_mul_mat_mxfp4_q8_1;
    spasm_kernel * k_mul_mat_id_bf16;
    spasm_kernel * k_mul_mat_id_bf16_vec;
    spasm_kernel * k_mul_mat_id_q5_k_q8_1;
    spasm_kernel * k_mul_mat_id_q3_k_q8_1;
    spasm_kernel * k_mul_mat_id_q2_k_q8_1;
    spasm_kernel * k_mul_mat_id_q5_k_q8_1_k512;
    spasm_kernel * k_mul_mat_id_q6_k_q8_1_k512;
    spasm_kernel * k_mul_mat_id_iq4_xs_q8_1;
    spasm_kernel * k_mul_mat_id_mxfp4_q8_1;
    spasm_kernel * k_tanh_f32;
    spasm_kernel * k_gelu_f32;
    spasm_kernel * k_log_f32;
    spasm_kernel * k_cpy_i32_f32;
    spasm_kernel * k_geglu_f32;
    spasm_kernel * k_swiglu_oai_f32;
    spasm_kernel * k_pad_f32;
    spasm_kernel * k_mul_mat_id_scale_f32;
    spasm_kernel * k_flash_attn_q8_0_vec_512;
    spasm_kernel * k_flash_attn_gqa8_vec_64;
    spasm_kernel * k_flash_attn_gqa8_vec_128;
    spasm_kernel * k_flash_attn_gqa8_vec;
    spasm_kernel * k_flash_attn_gqa8_vec_512;
    spasm_kernel * k_flash_attn_gqa_wmma_256;
    spasm_kernel * k_flash_attn_gqa_wmma_512;
    spasm_kernel * k_get_rows_q4_1;
    spasm_kernel * k_get_rows_q5_0;
    spasm_kernel * k_get_rows_q5_1;
    spasm_kernel * k_get_rows_iq4_nl;
    spasm_kernel * k_get_rows_nvfp4;
    spasm_kernel * k_get_rows_q1_0;
    spasm_kernel * k_get_rows_q2_0;
    spasm_kernel * k_get_rows_tq1_0;
    spasm_kernel * k_get_rows_tq2_0;
    spasm_kernel * k_get_rows_iq2_xxs;
    spasm_kernel * k_get_rows_iq2_xs;
    spasm_kernel * k_get_rows_iq2_s;
    spasm_kernel * k_get_rows_iq3_xxs;
    spasm_kernel * k_get_rows_iq3_s;
    spasm_kernel * k_get_rows_iq1_s;
    spasm_kernel * k_get_rows_iq1_m;
    spasm_kernel * k_mul_mat_q4_1_q8_1;
    spasm_kernel * k_mul_mat_q5_0_q8_1;
    spasm_kernel * k_mul_mat_q5_1_q8_1;
    spasm_kernel * k_mul_mat_iq4_nl_q8_1;
    spasm_kernel * k_mul_mat_nvfp4_q8_1;
    spasm_kernel * k_mul_mat_q1_0_q8_1;
    spasm_kernel * k_mul_mat_q2_0_q8_1;
    spasm_kernel * k_mul_mat_tq1_0_q8_1;
    spasm_kernel * k_mul_mat_tq2_0_q8_1;
    spasm_kernel * k_mul_mat_iq2_xxs_q8_1;
    spasm_kernel * k_mul_mat_iq2_xs_q8_1;
    spasm_kernel * k_mul_mat_iq2_s_q8_1;
    spasm_kernel * k_mul_mat_iq3_xxs_q8_1;
    spasm_kernel * k_mul_mat_iq3_s_q8_1;
    spasm_kernel * k_mul_mat_iq1_s_q8_1;
    spasm_kernel * k_mul_mat_iq1_m_q8_1;
    spasm_kernel * k_mul_mat_id_q4_1_q8_1;
    spasm_kernel * k_mul_mat_id_q5_0_q8_1;
    spasm_kernel * k_mul_mat_id_q5_1_q8_1;
    spasm_kernel * k_mul_mat_id_iq4_nl_q8_1;
    spasm_kernel * k_mul_mat_id_nvfp4_q8_1;
    spasm_kernel * k_mul_mat_id_q1_0_q8_1;
    spasm_kernel * k_mul_mat_id_q2_0_q8_1;
    spasm_kernel * k_mul_mat_id_tq1_0_q8_1;
    spasm_kernel * k_mul_mat_id_tq2_0_q8_1;
    spasm_kernel * k_mul_mat_id_iq2_xxs_q8_1;
    spasm_kernel * k_mul_mat_id_iq2_xs_q8_1;
    spasm_kernel * k_mul_mat_id_iq2_s_q8_1;
    spasm_kernel * k_mul_mat_id_iq3_xxs_q8_1;
    spasm_kernel * k_mul_mat_id_iq3_s_q8_1;
    spasm_kernel * k_mul_mat_id_iq1_s_q8_1;
    spasm_kernel * k_mul_mat_id_iq1_m_q8_1;
    spasm_kernel * k_mul_mat_f16_vec4;
    spasm_kernel * k_mul_mat_f16_vec1;
    spasm_kernel * k_mul_mat_f16_k4_m1;
    spasm_kernel * k_mul_mat_bf16_vec4;
    spasm_kernel * k_add_n_f32;
    spasm_kernel * k_concat_f32;
    spasm_kernel * k_concat_f32_flat;
    spasm_kernel * k_cpy_f32_transpose2d;
    spasm_kernel * k_cpy_f32_transpose2d_rdna35_w64;
    spasm_kernel * k_moe_group_ids;
    spasm_kernel * k_mul_mat_id_mxfp4_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_iq4_xs_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q4_k_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q4_k_q8_1_grp8_rdna35_w64;
    spasm_kernel * k_mul_mat_id_q6_k_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q5_k_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q5_k_q8_1_grp8_rdna35_w64;
    spasm_kernel * k_mul_mat_id_q5_k_k512_grp8_rdna35_w64;
    spasm_kernel * k_mul_mat_id_q2_k_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q3_k_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_nvfp4_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q8_0_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q5_0_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q4_0_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_iq4_nl_q8_1_grp8;
    spasm_kernel * k_mul_mat_q5_0_wmma;
    spasm_kernel * k_mul_mat_q5_0_wmma_lg;
    spasm_kernel * k_mul_mat_iq4_nl_wmma;
    spasm_kernel * k_mul_mat_iq4_nl_wmma_lg;
    spasm_kernel * k_mul_mat_mxfp4_wmma;
    spasm_kernel * k_mul_mat_mxfp4_wmma_lg;
    spasm_kernel * k_mul_mat_nvfp4_wmma;
    spasm_kernel * k_mul_mat_nvfp4_wmma_lg;
    spasm_kernel * k_mul_mat_q5_k_wmma;
    spasm_kernel * k_mul_mat_q5_k_wmma_lg;
    spasm_kernel * k_mul_mat_q2_k_wmma;
    spasm_kernel * k_mul_mat_q2_k_wmma_lg;
    spasm_kernel * k_mul_mat_q3_k_wmma;
    spasm_kernel * k_mul_mat_q3_k_wmma_lg;
    spasm_kernel * k_mul_mat_iq4_xs_wmma;
    spasm_kernel * k_mul_mat_iq4_xs_wmma_lg;
    spasm_kernel * k_mul_mat_iq4_xs_wmma_128x64;
    spasm_kernel * k_mul_mat_iq4_xs_wmma_64x128;
    spasm_kernel * k_moe_group_ids_32;
    spasm_kernel * k_moe_group_ids_64;
    spasm_kernel * k_mul_mat_id_q8_0_wmma32;
    spasm_kernel * k_mul_mat_id_q4_0_wmma32;
    spasm_kernel * k_mul_mat_id_q5_0_wmma32;
    spasm_kernel * k_mul_mat_id_iq4_nl_wmma32;
    spasm_kernel * k_mul_mat_id_mxfp4_wmma32;
    spasm_kernel * k_mul_mat_id_mxfp4_wmma64;
    spasm_kernel * k_mul_mat_id_nvfp4_wmma32;
    spasm_kernel * k_mul_mat_id_nvfp4_wmma64;
    spasm_kernel * k_mul_mat_id_q4_k_wmma32;
    spasm_kernel * k_mul_mat_id_q5_k_wmma32;
    spasm_kernel * k_mul_mat_id_q2_k_wmma32;
    spasm_kernel * k_mul_mat_id_q3_k_wmma32;
    spasm_kernel * k_mul_mat_id_q6_k_wmma32;
    spasm_kernel * k_mul_mat_id_iq4_xs_wmma32;
    spasm_kernel * k_mul_mat_id_q5_k_f32_k512;
    spasm_kernel * k_mul_mat_id_q6_k_f32_k512;
    spasm_kernel * k_mul_mat_id_q8_0_f32;
    spasm_kernel * k_mul_mat_id_q5_0_f32;
    spasm_kernel * k_mul_mat_id_q8_0_rdna35_w64;
    spasm_kernel * k_mul_mat_id_q6_k_rdna35_w64;
    spasm_kernel * k_mul_mat_id_iq4_xs_rdna35_w64;
    spasm_kernel * k_mul_mat_id_q2_k_rdna35_w64;
    spasm_kernel * k_mul_mat_id_q4_k_k512_rdna35_w64;
    spasm_kernel * k_mul_mat_id_q5_k_k512_rdna35_w64;
    spasm_kernel * k_mul_mat_id_q6_k_k512_rdna35_w64;
    spasm_kernel * k_mul_mat_id_iq4_xs_k512_rdna35_w64;
    spasm_kernel * k_mul_mat_id_nvfp4_rdna35_w64;
    spasm_kernel * k_rms_norm_mul_rope_f32;
    spasm_kernel * k_rms_norm_mul_mrope_f32;
    spasm_kernel * k_rope_set_rows_f16;
    spasm_kernel * k_rope_set_rows_q8_0;
    spasm_kernel * k_mrope_set_rows_f16;
    spasm_kernel * k_mrope_set_rows_q8_0;
    spasm_kernel * k_fwht_f32;
    spasm_kernel * k_fwht_set_rows_q8_0;

    struct spasm_ref_slot * ref_table;
    uint32_t ref_cap;
    uint32_t ref_epoch;
};

struct spasm_ggml_reg_ctx {
    spasm_ctx * ctx;
    size_t      n_devices;
    struct spasm_ggml_device_ctx dev_ctxs[SPASM_MAX_DEVICES];
    struct ggml_backend_device   devices[SPASM_MAX_DEVICES];
};

static struct spasm_ggml_reg_ctx g_reg_ctx;
static bool g_reg_initialized = false;

static uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int spasm_profile_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char * e = getenv("SPASM_PROFILE");
        if (e && (e[0] == '1' || e[0] == '2')) {
            mode = e[0] - '0';
        } else {
            mode = 0;
        }
    }
    return mode;
}

static uint64_t tensor_va(const struct ggml_tensor * t) {
    return (uint64_t)(uintptr_t)t->data;
}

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

static bool arch_is_rdna35(spasm_arch arch) {
    return arch == SPASM_ARCH_RDNA35_GFX1150 ||
           arch == SPASM_ARCH_RDNA35_GFX1151 ||
           arch == SPASM_ARCH_RDNA35_GFX1152 ||
           arch == SPASM_ARCH_RDNA35_GFX1153;
}

static bool arch_is_rdna4(spasm_arch arch) {
    return arch == SPASM_ARCH_RDNA4_GFX1200 ||
           arch == SPASM_ARCH_RDNA4_GFX1201;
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

static spasm_kernel * load_embedded_kernel_arch(
    spasm_ctx * ctx,
    spasm_device * dev,
    spasm_arch arch,
    const char * src,
    size_t len,
    const char * label
) {
    char * translated = NULL;
    const char * asm_src = src;
    size_t asm_len = len;
    if (arch_is_rdna35(arch) && strstr(src, ".arch gfx1150") == NULL) {
        translated = translate_rdna4_to_rdna35(src, len, &asm_len);
        if (!translated) {
            fprintf(stderr, "ggml-spasm: translate %s for RDNA3.5 failed (OOM)\n", label);
            return NULL;
        }
        asm_src = translated;
    }

    spasm_bytecode * bc = NULL;
    spasm_status st = spasm_assemble(ctx, SPASM_ARCH_UNKNOWN, asm_src, asm_len, &bc);
    free(translated);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: assemble %s failed (%d): %s\n",
                label, (int)st, spasm_last_error());
        return NULL;
    }

    spasm_kernel * kern = NULL;
    st = spasm_kernel_load(dev, spasm_bytecode_data(bc), spasm_bytecode_size(bc), &kern);
    spasm_bytecode_destroy(bc);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: load %s failed (%d): %s\n",
                label, (int)st, spasm_last_error());
        return NULL;
    }
    return kern;
}

static bool ensure_q8_1_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes) {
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
    spasm_status st = spasm_buffer_alloc_ex(bctx->dev_ctx->dev, alloc_bytes, SPASM_MEM_VRAM_PUBLIC, &bctx->q8_1_scratch);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: q8_1 scratch alloc(%zu) failed (%d): %s\n",
                alloc_bytes, (int)st, spasm_last_error());
        return false;
    }
    bctx->q8_1_scratch_va   = spasm_buffer_gpu_va(bctx->q8_1_scratch);
    bctx->q8_1_scratch_size = alloc_bytes;
    return true;
}

static bool ensure_q8_1_glu_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes) {
    if (bctx->q8_1_glu_scratch && bctx->q8_1_glu_scratch_size >= need_bytes) {
        return true;
    }
    if (bctx->q8_1_glu_scratch) {
        spasm_buffer_free(bctx->q8_1_glu_scratch);
        bctx->q8_1_glu_scratch      = NULL;
        bctx->q8_1_glu_scratch_va   = 0;
        bctx->q8_1_glu_scratch_size = 0;
        bctx->q8_1_glu_valid        = false;
    }
    size_t alloc_bytes = need_bytes < (512u << 10) ? (512u << 10) : ((need_bytes + 4095u) & ~(size_t)4095u);
    spasm_status st = spasm_buffer_alloc_ex(bctx->dev_ctx->dev, alloc_bytes, SPASM_MEM_VRAM_PUBLIC, &bctx->q8_1_glu_scratch);
    if (st != SPASM_OK) {
        return false;
    }
    bctx->q8_1_glu_scratch_va   = spasm_buffer_gpu_va(bctx->q8_1_glu_scratch);
    bctx->q8_1_glu_scratch_size = alloc_bytes;
    return true;
}

static bool ensure_src1_f32_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes) {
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
    spasm_status st = spasm_buffer_alloc_ex(bctx->dev_ctx->dev, alloc_bytes, SPASM_MEM_VRAM_PUBLIC, &bctx->src1_f32_scratch);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: src1_f32 scratch alloc(%zu) failed (%d): %s\n",
                alloc_bytes, (int)st, spasm_last_error());
        return false;
    }
    bctx->src1_f32_scratch_va   = spasm_buffer_gpu_va(bctx->src1_f32_scratch);
    bctx->src1_f32_scratch_size = alloc_bytes;
    return true;
}

static enum ggml_status dispatch_async(
    struct spasm_ggml_backend_ctx * bctx,
    spasm_kernel * kern,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
    uint32_t lds_bytes,
    const void * kernarg,
    size_t kernarg_size
) {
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

    spasm_status st = spasm_queue_dispatch_ex(
        bctx->queue, kern,
        grid_x, grid_y, grid_z,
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
/* Buffer interface                                                          */
/* ========================================================================= */

static void spasm_buf_free(ggml_backend_buffer_t buffer) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    if (bctx) {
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
    size_t buf_off = ((size_t)(uintptr_t)tensor->data - (size_t)bctx->gpu_va) + offset;
    const int pmode = spasm_profile_mode();
    double pt0 = (pmode == 1) ? now_us() : 0.0;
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
    if (spasm_buffer_alloc_ex(dctx->dev, SPASM_DMA_STAGING_BYTES, SPASM_MEM_HOST_COHERENT, &dctx->dma_staging) != SPASM_OK) {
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
    if (spasm_buffer_alloc_ex(dctx->dev, SPASM_IQ_LUT_TOTAL_BYTES, SPASM_MEM_VRAM_PUBLIC, &dctx->iq_lut_buf) != SPASM_OK) {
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

static uint64_t iq_lut_va_for_type(struct spasm_ggml_device_ctx * dctx, enum ggml_type type) {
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
    if (spasm_queue_create(dctx->dev, &dctx->dma_queue) != SPASM_OK) {
        return false;
    }
    dctx->k_dma_copy = load_embedded_kernel_arch(
        dctx->ctx, dctx->dev, dctx->arch,
        SPASM_KSRC_DMA_COPY_U32, SPASM_KLEN_DMA_COPY_U32, "dma_copy_u32"
    );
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
            if (spasm_device_dma_copy(
                    dctx->dev, staging_va, bctx->gpu_va + (uint64_t)(buf_off + done),
                    chunk, SPASM_SYNC_TIMEOUT_MS) != SPASM_OK) {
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
            if (spasm_queue_dispatch_sync(
                    dctx->dma_queue, dctx->k_dma_copy,
                    align_up_u32((n_u32 + 3u) / 4u, 256u), 1u, 1u,
                    256u, 1u, 1u,
                    &ka, sizeof(ka), SPASM_SYNC_TIMEOUT_MS) != SPASM_OK) {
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
    if (src->buffer->buft == &dctx->buft) {
        const uint64_t src_va = (uint64_t)(uintptr_t)src->data;
        if (spasm_device_dma_copy(dctx->dev, dst_va, src_va, nbytes, SPASM_SYNC_TIMEOUT_MS) == SPASM_OK) {
            return true;
        }
        return false;
    }
    if (src->buffer->buft == &dctx->host_buft) {
        struct spasm_ggml_host_buffer_ctx * src_hctx = (struct spasm_ggml_host_buffer_ctx *)src->buffer->context;
        if (src_hctx && src_hctx->gpu_va != 0 && nbytes >= 256u) {
            const size_t src_off = (size_t)((const char *)src->data - (const char *)src_hctx->host_ptr);
            if (spasm_device_dma_copy(dctx->dev, dst_va, src_hctx->gpu_va + (uint64_t)src_off, nbytes, SPASM_SYNC_TIMEOUT_MS) == SPASM_OK) {
                return true;
            }
        }
        return false;
    }
    return false;
}

static void spasm_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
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
        if (spasm_device_dma_copy(dctx->dev, dst_hctx->gpu_va + (uint64_t)dst_off, src_va, nbytes, SPASM_SYNC_TIMEOUT_MS) == SPASM_OK) {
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
        spasm_buffer_alloc_ex(dctx->dev, alloc_size, SPASM_MEM_HOST_COHERENT, &hctx->buf) == SPASM_OK) {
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

    spasm_status st = spasm_buffer_alloc_ex(dctx->dev, size, SPASM_MEM_VRAM_PUBLIC, &bctx->buf);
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

static enum ggml_status dispatch_cpy_like_3d(
    struct spasm_ggml_backend_ctx * bctx,
    spasm_kernel * kern,
    uint64_t base_s,
    uint64_t base_d,
    int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
    uint64_t s_nb0, uint64_t s_nb1, uint64_t s_nb2, uint64_t s_nb3,
    uint64_t d_nb0, uint64_t d_nb1, uint64_t d_nb2, uint64_t d_nb3
);

static bool can_use_fwht(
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
        bctx, bctx->k_fwht_f32,
        n_rows * 32u, 1u, 1u,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_fwht_set_rows_q8_0(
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
    return dispatch_async(
        bctx, bctx->k_fwht_set_rows_q8_0,
        n_blks_tok * 32u, n_tok, 1u,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_mul_mat_ex(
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
        bctx->q8_1_valid = false;
        spasm_kernel * cvt_k = (src1->type == GGML_TYPE_F16) ? bctx->k_cpy_f16_f32 : bctx->k_cpy_bf16_f32;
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

    spasm_kernel * kern = NULL;
    uint32_t k_arg = (uint32_t)K;
    switch (src0->type) {
        case GGML_TYPE_F32:
            if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_f32_vec4;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_f32;
            }
            break;
        case GGML_TYPE_F16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_f16_vec;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_f16;
            }
            break;
        case GGML_TYPE_BF16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_bf16_vec;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_bf16;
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
                kern  = bctx->k_mul_mat_q8_0_vec4;
                k_arg = (uint32_t)(K / 512);
            } else if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_q8_0_vec;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_q8_0;
            }
            break;
        case GGML_TYPE_Q4_0:
            if (K >= 512 && (K % 512) == 0) {
                kern  = bctx->k_mul_mat_q4_0_vec8;
                k_arg = (uint32_t)K;
            } else if (K >= 256 && (K % 256) == 0) {
                kern  = bctx->k_mul_mat_q4_0_vec4;
                k_arg = (uint32_t)K;
            } else {
                kern = bctx->k_mul_mat_q4_0;
            }
            break;
        case GGML_TYPE_Q4_K:
            if (K >= 1024 && (K % 1024) == 0) {
                kern = bctx->k_mul_mat_q4_k_vec2;
            } else {
                kern = bctx->k_mul_mat_q4_k_vec;
            }
            k_arg = (uint32_t)K;
            break;
        case GGML_TYPE_Q6_K:
            if (K >= 1024 && (K % 1024) == 0) {
                kern = bctx->k_mul_mat_q6_k_vec2;
            } else {
                kern = bctx->k_mul_mat_q6_k_vec;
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
            bctx, bctx->k_mul_mat_f16_k4_m1,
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
    const bool no_f16_src1 = (src0->type == GGML_TYPE_F16 &&
        (src1_prec == GGML_PREC_F32 || src1_prec == GGML_PREC_BF16));

    /* RDNA 3.5 zero-LDS 32x16 BF16 WMMA for small N (2..12), large K >= 1024 */
    if (bctx->has_wmma_mm && bias == NULL && src0->type == GGML_TYPE_BF16 &&
        bctx->k_mul_mat_bf16_wmma_16x16_rdna35 != NULL &&
        N >= 2 && N <= 12 && K >= 1024 && (K % 16) == 0 && can_3d &&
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
                bctx, bctx->k_mul_mat_bf16_wmma_16x16_rdna35,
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

    const bool use_wmma_small_n = (N >= 2 && !has_multi_col_q8_1 && M >= 64);
    if (bctx->has_wmma_mm && bias == NULL && !no_f16_src1 &&
        (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || is_new_quant_wmma) &&
        ((N >= 16 && !(src0->type == GGML_TYPE_Q4_K && N == 16 && K >= 256 && (K % 256) == 0)) || use_wmma_small_n) &&
        K >= 32 && (K % 32) == 0 &&
        (wmma_can_chunk_n ? can_3d_base : can_3d) &&
        src0->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        src1->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        dst->nb[1]  <= (size_t)(UINT32_MAX / 64u)) {
        spasm_kernel * wmma_kern = NULL;
        uint32_t wmma_bm = 64u;
        uint32_t wmma_bn = 64u;
        uint32_t wmma_wg = 128u;
        if (can_wmma_64x128) {
            wmma_bm = 64u;
            wmma_bn = 128u;
            wmma_wg = 256u;
            switch (src0->type) {
                case GGML_TYPE_Q8_0:   wmma_kern = bctx->k_mul_mat_q8_0_wmma_64x128;   break;
                case GGML_TYPE_Q4_0:   wmma_kern = bctx->k_mul_mat_q4_0_wmma_64x128;   break;
                case GGML_TYPE_Q4_1:   wmma_kern = bctx->k_mul_mat_q4_1_wmma_64x128;   break;
                case GGML_TYPE_Q4_K:   wmma_kern = bctx->k_mul_mat_q4_k_wmma_64x128;   break;
                case GGML_TYPE_Q6_K:   wmma_kern = bctx->k_mul_mat_q6_k_wmma_64x128;   break;
                default:               wmma_kern = bctx->k_mul_mat_iq4_xs_wmma_64x128; break;
            }
        } else if (can_wmma_128x64) {
            wmma_bm = 128u;
            wmma_bn = 64u;
            wmma_wg = 256u;
            switch (src0->type) {
                case GGML_TYPE_Q8_0:   wmma_kern = bctx->k_mul_mat_q8_0_wmma_128x64;   break;
                case GGML_TYPE_Q4_0:   wmma_kern = bctx->k_mul_mat_q4_0_wmma_128x64;   break;
                case GGML_TYPE_Q4_1:   wmma_kern = bctx->k_mul_mat_q4_1_wmma_128x64;   break;
                case GGML_TYPE_Q4_K:   wmma_kern = bctx->k_mul_mat_q4_k_wmma_128x64;   break;
                case GGML_TYPE_Q6_K:   wmma_kern = bctx->k_mul_mat_q6_k_wmma_128x64;   break;
                default:               wmma_kern = bctx->k_mul_mat_iq4_xs_wmma_128x64; break;
            }
        } else if (can_wmma_lg) {
            wmma_bm = 128u;
            wmma_bn = 128u;
            wmma_wg = 256u;
            switch (src0->type) {
                case GGML_TYPE_Q8_0:   wmma_kern = bctx->k_mul_mat_q8_0_wmma_lg;   break;
                case GGML_TYPE_F16:    wmma_kern = bctx->k_mul_mat_f16_wmma_lg;    break;
                case GGML_TYPE_BF16:   wmma_kern = bctx->k_mul_mat_bf16_wmma_lg;   break;
                case GGML_TYPE_Q4_0:   wmma_kern = bctx->k_mul_mat_q4_0_wmma_lg;   break;
                case GGML_TYPE_Q4_1:   wmma_kern = bctx->k_mul_mat_q4_1_wmma_lg;   break;
                case GGML_TYPE_Q4_K:   wmma_kern = bctx->k_mul_mat_q4_k_wmma_lg;   break;
                case GGML_TYPE_Q6_K:   wmma_kern = bctx->k_mul_mat_q6_k_wmma_lg;   break;
                case GGML_TYPE_Q5_0:   wmma_kern = bctx->k_mul_mat_q5_0_wmma_lg;   break;
                case GGML_TYPE_IQ4_NL: wmma_kern = bctx->k_mul_mat_iq4_nl_wmma_lg; break;
                case GGML_TYPE_MXFP4:  wmma_kern = bctx->k_mul_mat_mxfp4_wmma_lg;  break;
                case GGML_TYPE_NVFP4:  wmma_kern = bctx->k_mul_mat_nvfp4_wmma_lg;  break;
                case GGML_TYPE_Q5_K:   wmma_kern = bctx->k_mul_mat_q5_k_wmma_lg;   break;
                case GGML_TYPE_Q2_K:   wmma_kern = bctx->k_mul_mat_q2_k_wmma_lg;   break;
                case GGML_TYPE_Q3_K:   wmma_kern = bctx->k_mul_mat_q3_k_wmma_lg;   break;
                default:               wmma_kern = bctx->k_mul_mat_iq4_xs_wmma_lg; break;
            }
        } else {
            switch (src0->type) {
                case GGML_TYPE_Q8_0:   wmma_kern = bctx->k_mul_mat_q8_0_wmma;      break;
                case GGML_TYPE_F16:    wmma_kern = bctx->k_mul_mat_f16_wmma;       break;
                case GGML_TYPE_BF16:   wmma_kern = bctx->k_mul_mat_bf16_wmma;      break;
                case GGML_TYPE_Q4_0:   wmma_kern = bctx->k_mul_mat_q4_0_wmma;      break;
                case GGML_TYPE_Q4_1:   wmma_kern = bctx->k_mul_mat_q4_1_wmma;      break;
                case GGML_TYPE_Q4_K:   wmma_kern = bctx->k_mul_mat_q4_k_wmma;      break;
                case GGML_TYPE_Q6_K:   wmma_kern = bctx->k_mul_mat_q6_k_wmma;      break;
                case GGML_TYPE_Q5_0:   wmma_kern = bctx->k_mul_mat_q5_0_wmma;      break;
                case GGML_TYPE_IQ4_NL: wmma_kern = bctx->k_mul_mat_iq4_nl_wmma;    break;
                case GGML_TYPE_MXFP4:  wmma_kern = bctx->k_mul_mat_mxfp4_wmma;     break;
                case GGML_TYPE_NVFP4:  wmma_kern = bctx->k_mul_mat_nvfp4_wmma;     break;
                case GGML_TYPE_Q5_K:   wmma_kern = bctx->k_mul_mat_q5_k_wmma;      break;
                case GGML_TYPE_Q2_K:   wmma_kern = bctx->k_mul_mat_q2_k_wmma;      break;
                case GGML_TYPE_Q3_K:   wmma_kern = bctx->k_mul_mat_q3_k_wmma;      break;
                default:               wmma_kern = bctx->k_mul_mat_iq4_xs_wmma;    break;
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

    /* Fast small-M, small-K F32 GEMM (scalar-loaded A, 64 N cols/WG) */
    if (bias == NULL && can_3d && src0->type == GGML_TYPE_F32 &&
        M <= 8 && M <= 65535 && N >= 16 && K <= 64 &&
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
                bctx, bctx->k_mul_mat_f32_small_k,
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
                bctx, bctx->k_mul_mat_f32_tile,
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

    /* RDNA 3.5 Wave64 1-row/wave 2x-pipelined F32 GEMV (N=1, M>64, K>=256, K%4==0) */
    if (can_3d && src0->type == GGML_TYPE_F32 &&
        N == 1 && M > 64 && K >= 256 && (K % 4) == 0 &&
        bctx->k_mul_mat_f32_rdna35_w64 != NULL &&
        (uint64_t)M * 64u <= (uint64_t)UINT32_MAX) {
        const uint32_t gx = (uint32_t)M * 64u;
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
                bctx, bctx->k_mul_mat_f32_rdna35_w64,
                gx, (uint32_t)N, (uint32_t)src1->ne[2],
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
                bctx, bctx->k_mul_mat_f32_sk,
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
            src0->type == GGML_TYPE_F16 && N == 1 && K >= 512 &&
            bctx->k_mul_mat_f16_rdna35_w64 != NULL &&
            (uint64_t)M * 64u <= (uint64_t)UINT32_MAX
        );
        const bool use_bf16_r35_w64 = (
            src0->type == GGML_TYPE_BF16 && N == 1 && K >= 512 &&
            bctx->k_mul_mat_bf16_rdna35_w64 != NULL &&
            (uint64_t)M * 64u <= (uint64_t)UINT32_MAX
        );
        const bool use_b16_r35_w64 = use_f16_r35_w64 || use_bf16_r35_w64;
        const bool use_f16_vec1 = !use_b16_r35_w64 && (src0->type == GGML_TYPE_F16 && M <= 512 && N <= 4);
        spasm_kernel * b16_kern = use_f16_r35_w64
            ? bctx->k_mul_mat_f16_rdna35_w64
            : (use_bf16_r35_w64
                ? bctx->k_mul_mat_bf16_rdna35_w64
                : (use_f16_vec1
                    ? bctx->k_mul_mat_f16_vec1
                    : (src0->type == GGML_TYPE_F16)
                        ? bctx->k_mul_mat_f16_vec4
                        : bctx->k_mul_mat_bf16_vec4));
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
                enum ggml_status st = dispatch_async(
                    bctx, b16_kern,
                    gx, (uint32_t)chunk_n, (uint32_t)src1->ne[2],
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
    if (can_3d && N == 1 && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX &&
        src0->type == GGML_TYPE_Q8_0 && K >= 1024 && (K % 32) == 0 && bctx->k_mul_mat_q8_0_rdna35_w64 != NULL) {
        spasm_kernel * r35_f32_kern = bctx->k_mul_mat_q8_0_rdna35_w64;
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
    spasm_kernel * q8_1_kern = NULL;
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
            q8_1_kern = bctx->k_mul_mat_q4_1_q8_1;
        } else if (src0->type == GGML_TYPE_Q5_0) {
            q8_1_kern = (N == 1 && K >= 32 && (K % 32) == 0 && bctx->k_mul_mat_q5_0_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? bctx->k_mul_mat_q5_0_rdna35_w64
                : bctx->k_mul_mat_q5_0_q8_1;
        } else if (src0->type == GGML_TYPE_Q5_1) {
            q8_1_kern = bctx->k_mul_mat_q5_1_q8_1;
        } else if (src0->type == GGML_TYPE_Q5_K) {
            q8_1_kern = (N >= 2 && K >= 256 && (K % 256) == 0)
                ? (bctx->has_wmma_rdna4 ? bctx->k_mul_mat_q5_k_q8_1_mc : bctx->k_mul_mat_q5_k_q8_1_v8)
                : ((N == 1 && K >= 256 && (K % 256) == 0 && bctx->k_mul_mat_q5_k_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                    ? bctx->k_mul_mat_q5_k_rdna35_w64
                    : bctx->k_mul_mat_q5_k_q8_1);
        } else if (src0->type == GGML_TYPE_Q3_K) {
            q8_1_kern = (N == 1 && K >= 256 && (K % 256) == 0 && bctx->k_mul_mat_q3_k_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? bctx->k_mul_mat_q3_k_rdna35_w64
                : bctx->k_mul_mat_q3_k_q8_1;
        } else if (src0->type == GGML_TYPE_Q2_K) {
            q8_1_kern = (N == 1 && K >= 256 && (K % 256) == 0 && bctx->k_mul_mat_q2_k_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? bctx->k_mul_mat_q2_k_rdna35_w64
                : bctx->k_mul_mat_q2_k_q8_1;
        } else if (src0->type == GGML_TYPE_IQ4_NL) {
            q8_1_kern = (N == 1 && K >= 32 && (K % 32) == 0 && bctx->k_mul_mat_iq4_nl_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? bctx->k_mul_mat_iq4_nl_rdna35_w64
                : bctx->k_mul_mat_iq4_nl_q8_1;
        } else if (src0->type == GGML_TYPE_IQ4_XS) {
            q8_1_kern = (N >= 2 && K >= 256 && (K % 256) == 0)
                ? (bctx->has_wmma_rdna4 ? bctx->k_mul_mat_iq4_xs_q8_1_mc : bctx->k_mul_mat_iq4_xs_q8_1_v8)
                : ((N == 1 && K >= 256 && (K % 256) == 0 && bctx->k_mul_mat_iq4_xs_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                    ? bctx->k_mul_mat_iq4_xs_rdna35_w64
                    : bctx->k_mul_mat_iq4_xs_q8_1);
        } else if (src0->type == GGML_TYPE_NVFP4) {
            q8_1_kern = bctx->k_mul_mat_nvfp4_q8_1;
        } else if (src0->type == GGML_TYPE_Q1_0) {
            q8_1_kern = bctx->k_mul_mat_q1_0_q8_1;
        } else if (src0->type == GGML_TYPE_Q2_0) {
            q8_1_kern = bctx->k_mul_mat_q2_0_q8_1;
        } else if (src0->type == GGML_TYPE_TQ1_0) {
            q8_1_kern = bctx->k_mul_mat_tq1_0_q8_1;
        } else if (src0->type == GGML_TYPE_TQ2_0) {
            q8_1_kern = bctx->k_mul_mat_tq2_0_q8_1;
        } else if (src0->type == GGML_TYPE_IQ2_XXS) {
            q8_1_kern = bctx->k_mul_mat_iq2_xxs_q8_1;
        } else if (src0->type == GGML_TYPE_IQ2_XS) {
            q8_1_kern = bctx->k_mul_mat_iq2_xs_q8_1;
        } else if (src0->type == GGML_TYPE_IQ2_S) {
            q8_1_kern = bctx->k_mul_mat_iq2_s_q8_1;
        } else if (src0->type == GGML_TYPE_IQ3_XXS) {
            q8_1_kern = bctx->k_mul_mat_iq3_xxs_q8_1;
        } else if (src0->type == GGML_TYPE_IQ3_S) {
            q8_1_kern = bctx->k_mul_mat_iq3_s_q8_1;
        } else if (src0->type == GGML_TYPE_IQ1_S) {
            q8_1_kern = bctx->k_mul_mat_iq1_s_q8_1;
        } else if (src0->type == GGML_TYPE_IQ1_M) {
            q8_1_kern = bctx->k_mul_mat_iq1_m_q8_1;
        } else {
            q8_1_kern = bctx->k_mul_mat_mxfp4_q8_1;
        }
    } else if (can_3d && N >= 1 && (N <= 16 || !bctx->has_wmma_mm)) {
        if (src0->type == GGML_TYPE_Q4_K) {
            q8_1_kern = (N == 1 && K >= 256 && (K % 256) == 0 && bctx->k_mul_mat_q4_k_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? bctx->k_mul_mat_q4_k_rdna35_w64
                : ((N >= 5 && K >= 256 && (K % 256) == 0 && bctx->k_mul_mat_q4_k_q8_1_mc_rdna35 != NULL)
                    ? bctx->k_mul_mat_q4_k_q8_1_mc_rdna35
                    : ((N >= 2 && K >= 256 && (K % 256) == 0 && bctx->k_mul_mat_q4_k_q8_1_rdna35_w64 != NULL)
                        ? bctx->k_mul_mat_q4_k_q8_1_rdna35_w64
                        : ((N == 1 || K < 256 || (K % 256) != 0)
                            ? bctx->k_mul_mat_q4_k_q8_1_v1
                            : (bctx->has_wmma_rdna4 ? bctx->k_mul_mat_q4_k_q8_1_mc : bctx->k_mul_mat_q4_k_q8_1))));
        } else if (src0->type == GGML_TYPE_Q6_K && (N <= 15 || !bctx->has_wmma_mm)) {
            q8_1_kern = (N == 1 && K >= 256 && (K % 256) == 0 && bctx->k_mul_mat_q6_k_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? bctx->k_mul_mat_q6_k_rdna35_w64
                : ((N == 1 || K < 256 || (K % 256) != 0) ? bctx->k_mul_mat_q6_k_q8_1_v1 : bctx->k_mul_mat_q6_k_q8_1);
        } else if (src0->type == GGML_TYPE_Q4_0 && (N <= 15 || !bctx->has_wmma_mm) && K >= 1024 && (K % 1024) == 0) {
            q8_1_kern = (N == 1) ? bctx->k_mul_mat_q4_0_q8_1_v1 : bctx->k_mul_mat_q4_0_q8_1;
        } else if (src0->type == GGML_TYPE_Q8_0 && bias == NULL && bctx->k_mul_mat_q8_0_q8_1_smallk_rdna35_w64 != NULL &&
                   (N <= 15 || !bctx->has_wmma_mm) && (K == 256 || K == 512)) {
            q8_1_kern = bctx->k_mul_mat_q8_0_q8_1_smallk_rdna35_w64;
        } else if (src0->type == GGML_TYPE_Q8_0 && bias == NULL && bctx->k_mul_mat_q8_0_q8_1_rdna35_w64 != NULL &&
                   (N <= 15 || !bctx->has_wmma_mm) && K >= 32 && (K % 32) == 0) {
            q8_1_kern = bctx->k_mul_mat_q8_0_q8_1_rdna35_w64;
        } else if (src0->type == GGML_TYPE_Q8_0 && (N >= 2 || !bctx->has_wmma_rdna4) && (N <= 15 || !bctx->has_wmma_mm) && K >= 64 && (K % 64) == 0) {
            q8_1_kern = bctx->k_mul_mat_q8_0_q8_1;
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
                        bctx, bctx->k_quantize_q8_1,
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
                const bool is_wmma_i8_16x16 = bctx->has_wmma_rdna4 && (
                    q8_1_kern == bctx->k_mul_mat_q4_k_q8_1_mc ||
                    q8_1_kern == bctx->k_mul_mat_q5_k_q8_1_mc ||
                    q8_1_kern == bctx->k_mul_mat_iq4_xs_q8_1_mc
                );
                const bool is_wmma_i8_32x16_r35 = (q8_1_kern == bctx->k_mul_mat_q4_k_q8_1_mc_rdna35);
                const bool is_wg128_2row = (q8_1_kern == bctx->k_mul_mat_iq4_xs_q8_1);
                const bool is_wg256_v8_m3 = (
                    q8_1_kern == bctx->k_mul_mat_q5_k_q8_1_v8 ||
                    q8_1_kern == bctx->k_mul_mat_iq4_xs_q8_1_v8
                );
                const bool is_rdna35_w64_smallk = (
                    q8_1_kern == bctx->k_mul_mat_q8_0_q8_1_smallk_rdna35_w64
                );
                const bool is_rdna35_w64_4row_c4 = (
                    q8_1_kern == bctx->k_mul_mat_q8_0_q8_1_rdna35_w64 ||
                    q8_1_kern == bctx->k_mul_mat_q4_k_q8_1_rdna35_w64
                );
                const bool is_rdna35_w64_4row = false;
                const bool is_rdna35_w64_2row = false;
                const bool is_rdna35_w64_1row = (
                    q8_1_kern == bctx->k_mul_mat_q4_k_rdna35_w64 ||
                    q8_1_kern == bctx->k_mul_mat_q5_k_rdna35_w64 ||
                    q8_1_kern == bctx->k_mul_mat_q6_k_rdna35_w64 ||
                    q8_1_kern == bctx->k_mul_mat_iq4_xs_rdna35_w64 ||
                    q8_1_kern == bctx->k_mul_mat_q2_k_rdna35_w64 ||
                    q8_1_kern == bctx->k_mul_mat_q3_k_rdna35_w64 ||
                    q8_1_kern == bctx->k_mul_mat_iq4_nl_rdna35_w64 ||
                    q8_1_kern == bctx->k_mul_mat_q5_0_rdna35_w64
                );
                const bool is_rdna35_w64 = is_rdna35_w64_1row || is_rdna35_w64_2row || is_rdna35_w64_4row;
                const bool is_v1_layout = !is_wmma_i8_16x16 && !is_wmma_i8_32x16_r35 && !is_wg256_v8_m3 && !is_rdna35_w64 && !is_rdna35_w64_4row_c4 && !is_rdna35_w64_smallk && (
                    is_m3_q8_1 ||
                    q8_1_kern == bctx->k_mul_mat_q4_k_q8_1_v1 ||
                    q8_1_kern == bctx->k_mul_mat_q6_k_q8_1_v1 ||
                    q8_1_kern == bctx->k_mul_mat_q4_0_q8_1_v1
                );
                const uint32_t mm_gx_k = is_rdna35_w64_smallk
                    ? ((K == 256) ? ((((uint32_t)M + 3u) / 4u) * 64u) : ((((uint32_t)M + 1u) / 2u) * 64u))
                    : (is_rdna35_w64_4row_c4
                    ? ((uint32_t)M * 64u)
                    : (is_rdna35_w64_4row
                        ? ((((uint32_t)M + 3u) / 4u) * 64u)
                        : (is_rdna35_w64_2row
                            ? ((((uint32_t)M + 1u) / 2u) * 64u)
                            : (is_rdna35_w64_1row
                                ? ((uint32_t)M * 64u)
                                : (is_wmma_i8_32x16_r35
                                    ? ((((uint32_t)M + 31u) / 32u) * 128u)
                                    : (is_wmma_i8_16x16
                                        ? ((((uint32_t)M + 15u) / 16u) * 128u)
                                        : (is_wg128_2row
                                            ? ((((uint32_t)M + 7u) / 8u) * 128u)
                                            : (is_v1_layout ? ((((uint32_t)M + 3u) / 4u) * 32u) : ((((uint32_t)M + 15u) / 16u) * 256u)))))))));
                const uint32_t mm_wg_k = (is_rdna35_w64_4row_c4 || is_rdna35_w64_smallk) ? 64u : (is_rdna35_w64 ? 64u : ((is_wmma_i8_16x16 || is_wmma_i8_32x16_r35) ? 128u : (is_wg128_2row ? 128u : (is_v1_layout ? 32u : 256u))));
                const uint32_t mm_gy   = (is_rdna35_w64_4row_c4 || is_rdna35_w64_smallk)
                    ? (((uint32_t)N + 3u) / 4u)
                    : ((is_wmma_i8_16x16 || is_wmma_i8_32x16_r35)
                        ? (((uint32_t)N + 15u) / 16u)
                        : ((is_v1_layout || is_rdna35_w64) ? (uint32_t)N : (((uint32_t)N + 7u) / 8u)));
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

    const bool is_q8_vec  = (kern == bctx->k_mul_mat_q8_0_vec);
    const bool is_vec8    = (kern == bctx->k_mul_mat_q8_0_vec4 || kern == bctx->k_mul_mat_q4_0_vec4 || kern == bctx->k_mul_mat_q4_0_vec8 || kern == bctx->k_mul_mat_q4_k_vec);
    const bool is_vec4    = (kern == bctx->k_mul_mat_q6_k_vec || kern == bctx->k_mul_mat_q4_k_vec2 || kern == bctx->k_mul_mat_q6_k_vec2);
    const bool is_f32_v4  = (kern == bctx->k_mul_mat_f32_vec4);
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

static enum ggml_status op_mul_mat(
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
                bctx, bctx->k_mul_f32,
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
                    bctx, bctx->k_mul_f32,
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

static int binop_type_id(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return 0;
        case GGML_TYPE_F16:  return 1;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_I32:  return 3;
        default:             return -1;
    }
}

static uint32_t u32_div_magic(uint32_t d) {
    return (d <= 1u) ? 0u : (uint32_t)((0x100000000ULL + (uint64_t)d - 1ULL) / (uint64_t)d);
}

static enum ggml_status op_binary_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    spasm_kernel * kern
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
            bctx, bctx->k_binop_4d,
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
        dst->ne[1] <= 65535 &&
        (src1->ne[1] == 1 || src1->ne[1] == dst->ne[1]) &&
        src0->nb[1] <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX;
    const bool can_3d_yz =
        can_2d_y &&
        dst->ne[2] <= 65535 &&
        (src1->ne[2] == 1 || src1->ne[2] == dst->ne[2]) &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        src1->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const int64_t i13 = i3 % src1->ne[3];
        if (can_3d_yz) {
            struct ka_binary ka = {
                .ptr_a = base_a + (uint64_t)i3  * src0->nb[3],
                .ptr_b = base_b + (uint64_t)i13 * src1->nb[3],
                .ptr_c = base_c + (uint64_t)i3  * dst->nb[3],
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
            const int64_t i12 = i2 % src1->ne[2];
            if (can_2d_y) {
                struct ka_binary ka = {
                    .ptr_a = base_a + (uint64_t)i2  * src0->nb[2] + (uint64_t)i3  * src0->nb[3],
                    .ptr_b = base_b + (uint64_t)i12 * src1->nb[2] + (uint64_t)i13 * src1->nb[3],
                    .ptr_c = base_c + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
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
                    grid_x, (uint32_t)dst->ne[1], 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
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
    spasm_kernel * kern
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
                .min_val = p0,
                .max_val = p1,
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

static enum ggml_status op_scale_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    return op_unary_2p_f32(bctx, dst, bctx->k_scale_f32);
}

static enum ggml_status dispatch_cpy_like_3d(
    struct spasm_ggml_backend_ctx * bctx,
    spasm_kernel * kern,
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
        (kern == bctx->k_cpy_f32_q8_0) ||
        (kern == bctx->k_cpy_q8_0_f32) ||
        (kern == bctx->k_cpy_q8_0_q8_0);
    const bool is_q16_blk =
        (kern == bctx->k_cpy_f32_q4_0) || (kern == bctx->k_cpy_f32_q4_1) ||
        (kern == bctx->k_cpy_f32_q5_0) || (kern == bctx->k_cpy_f32_q5_1) ||
        (kern == bctx->k_cpy_q4_0_f32) || (kern == bctx->k_cpy_q4_1_f32) ||
        (kern == bctx->k_cpy_q5_0_f32) || (kern == bctx->k_cpy_q5_1_f32);
    const bool is_blk = is_q8_blk || is_q16_blk;

    /* Collapse leading size-1 dimensions so WG lanes cover the first non-trivial axis */
    while (!is_blk && ne0 == 1 && (ne1 > 1 || ne2 > 1 || ne3 > 1)) {
        ne0 = ne1; s_nb0 = s_nb1; d_nb0 = d_nb1;
        ne1 = ne2; s_nb1 = s_nb2; d_nb1 = d_nb2;
        ne2 = ne3; s_nb2 = s_nb3; d_nb2 = d_nb3;
        ne3 = 1;
    }

    if (kern == bctx->k_cpy_f32_f32 &&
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
            bctx->k_cpy_f32_transpose2d_rdna35_w64 != NULL &&
            (ne0 % 4) == 0 && (ne1 % 4) == 0 &&
            (s_nb0 % 4) == 0 && (d_nb1 % 4) == 0
        );
        spasm_kernel * tr_kern = use_r35_w64
            ? bctx->k_cpy_f32_transpose2d_rdna35_w64
            : bctx->k_cpy_f32_transpose2d;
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
    if (kern == bctx->k_cpy_f32_f32 &&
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
                    bctx, bctx->k_transpose_f32,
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
        ne1 <= 65535 &&
        s_nb1 <= (uint64_t)UINT32_MAX &&
        s_nb2 <= (uint64_t)UINT32_MAX &&
        d_nb1 <= (uint64_t)UINT32_MAX &&
        d_nb2 <= (uint64_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        if (can_3d_chunk) {
            for (int64_t i2 = 0; i2 < ne2; i2 += 65535) {
                const uint32_t chunk_z = (uint32_t)((ne2 - i2 > 65535) ? 65535 : (ne2 - i2));
                struct ka_cpy ka = {
                    .ptr_src = base_s + (uint64_t)i2 * s_nb2 + (uint64_t)i3 * s_nb3,
                    .ptr_dst = base_d + (uint64_t)i2 * d_nb2 + (uint64_t)i3 * d_nb3,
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
                    grid_x, (uint32_t)ne1, chunk_z,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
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

static enum ggml_status op_unary_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    spasm_kernel * kern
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

static int unary_dtype_code(enum ggml_type t) {
    if (t == GGML_TYPE_F32)  return 0;
    if (t == GGML_TYPE_F16)  return 1;
    if (t == GGML_TYPE_BF16) return 2;
    return -1;
}

static int unary_op_to_ext_id(enum ggml_unary_op uop) {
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

static enum ggml_status op_unary_ext(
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
    if (bctx->k_glu_q8_1_rdna35_w64 != NULL &&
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
                bctx, bctx->k_glu_q8_1_rdna35_w64,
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
            bctx->q8_1_src_hi = base_d + (uint64_t)ggml_nbytes(dst);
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
            bctx, bctx->k_unary_ext,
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
                        bctx, bctx->k_unary_ext,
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
                        bctx, bctx->k_unary_ext,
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

static enum ggml_status op_concat(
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
                bctx, bctx->k_concat_f32_flat,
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
            bctx, bctx->k_concat_f32,
            align_up_u32((uint32_t)dst->ne[0], 64u), (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    enum ggml_status st = dispatch_cpy_like_3d(
        bctx, bctx->k_cpy_f32_f32,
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
        bctx, bctx->k_cpy_f32_f32,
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

static bool cpy_is_kv_quant(enum ggml_type t) {
    return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
           t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1;
}

static bool cpy_is_scalar_float(enum ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

static spasm_kernel * cpy_select_direct_kernel(
    const struct spasm_ggml_backend_ctx * bctx,
    enum ggml_type st,
    enum ggml_type dt,
    bool * out_is_qblk
) {
    *out_is_qblk = false;
    if ((st == GGML_TYPE_F32 && dt == GGML_TYPE_F32) ||
        (st == GGML_TYPE_I32 && dt == GGML_TYPE_I32)) {
        return bctx->k_cpy_f32_f32;
    }
    if ((st == GGML_TYPE_F16  && dt == GGML_TYPE_F16)  ||
        (st == GGML_TYPE_BF16 && dt == GGML_TYPE_BF16) ||
        (st == GGML_TYPE_I16  && dt == GGML_TYPE_I16)) {
        return bctx->k_cpy_b16_b16;
    }
    if (st == GGML_TYPE_I8 && dt == GGML_TYPE_I8) {
        return bctx->k_cpy_b8_b8;
    }
    if (st == GGML_TYPE_I32  && dt == GGML_TYPE_F32)  return bctx->k_cpy_i32_f32;
    if (st == GGML_TYPE_F32  && dt == GGML_TYPE_I32)  return bctx->k_cpy_f32_i32;
    if (st == GGML_TYPE_F32  && dt == GGML_TYPE_F16)  return bctx->k_cpy_f32_f16;
    if (st == GGML_TYPE_F16  && dt == GGML_TYPE_F32)  return bctx->k_cpy_f16_f32;
    if (st == GGML_TYPE_F32  && dt == GGML_TYPE_BF16) return bctx->k_cpy_f32_bf16;
    if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_F32)  return bctx->k_cpy_bf16_f32;
    if (st == GGML_TYPE_F16  && dt == GGML_TYPE_BF16) return bctx->k_cpy_f16_bf16;
    if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_F16)  return bctx->k_cpy_bf16_f16;
    if (st == GGML_TYPE_F32 && dt == GGML_TYPE_Q8_0) { *out_is_qblk = true; return bctx->k_cpy_f32_q8_0; }
    if (st == GGML_TYPE_F32 && dt == GGML_TYPE_Q4_0) { *out_is_qblk = true; return bctx->k_cpy_f32_q4_0; }
    if (st == GGML_TYPE_F32 && dt == GGML_TYPE_Q4_1) { *out_is_qblk = true; return bctx->k_cpy_f32_q4_1; }
    if (st == GGML_TYPE_F32 && dt == GGML_TYPE_Q5_0) { *out_is_qblk = true; return bctx->k_cpy_f32_q5_0; }
    if (st == GGML_TYPE_F32 && dt == GGML_TYPE_Q5_1) { *out_is_qblk = true; return bctx->k_cpy_f32_q5_1; }
    if (st == GGML_TYPE_Q8_0 && dt == GGML_TYPE_F32) { *out_is_qblk = true; return bctx->k_cpy_q8_0_f32; }
    if (st == GGML_TYPE_Q4_0 && dt == GGML_TYPE_F32) { *out_is_qblk = true; return bctx->k_cpy_q4_0_f32; }
    if (st == GGML_TYPE_Q4_1 && dt == GGML_TYPE_F32) { *out_is_qblk = true; return bctx->k_cpy_q4_1_f32; }
    if (st == GGML_TYPE_Q5_0 && dt == GGML_TYPE_F32) { *out_is_qblk = true; return bctx->k_cpy_q5_0_f32; }
    if (st == GGML_TYPE_Q5_1 && dt == GGML_TYPE_F32) { *out_is_qblk = true; return bctx->k_cpy_q5_1_f32; }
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
            bctx, bctx->k_cpy_b16_b16,
            base_s, base_d,
            (int64_t)(row_bytes / 2u), ne1, ne2, ne3,
            2u, s_nb1, s_nb2, s_nb3,
            2u, d_nb1, d_nb2, d_nb3
        );
    }
    return dispatch_cpy_like_3d(
        bctx, bctx->k_cpy_b8_b8,
        base_s, base_d,
        (int64_t)row_bytes, ne1, ne2, ne3,
        1u, s_nb1, s_nb2, s_nb3,
        1u, d_nb1, d_nb2, d_nb3
    );
}

static enum ggml_status op_cpy(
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
                return dispatch_async(bctx, bctx->k_cpy_q8_0_q8_0,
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
        if (!ensure_q8_1_scratch(bctx, total_bytes)) {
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
        if (!ensure_q8_1_scratch(bctx, f32_bytes)) {
            return GGML_STATUS_FAILED;
        }
        bctx->q8_1_valid = false;
        const uint64_t tmp_va = bctx->q8_1_scratch_va;
        bool is_q1 = false, is_q2 = false;
        spasm_kernel * k1 = cpy_select_direct_kernel(bctx, src0->type, GGML_TYPE_F32, &is_q1);
        spasm_kernel * k2 = cpy_select_direct_kernel(bctx, GGML_TYPE_F32, dst->type, &is_q2);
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
    spasm_kernel * kern = cpy_select_direct_kernel(bctx, src0->type, dst->type, &is_qblk);
    if (!kern) {
        return GGML_STATUS_FAILED;
    }

    /* Fast path: both contiguous */
    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        if (kern == bctx->k_cpy_f32_f32 && n_elem >= 4096 && (n_elem % 4096) == 0) {
            struct ka_cpy ka = {
                .ptr_src = base_s,
                .ptr_dst = base_d,
                .n       = (uint32_t)n_elem,
            };
            return dispatch_async(
                bctx, bctx->k_cpy_f32_vec,
                (uint32_t)(n_elem / 4096) * 256u, 1u, 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
        }
        const uint32_t n_units = is_qblk ? (uint32_t)(n_elem / 32) : (uint32_t)n_elem;
        const bool is_q8_4l = (kern == bctx->k_cpy_f32_q8_0 || kern == bctx->k_cpy_q8_0_f32);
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
    if (!ensure_q8_1_scratch(bctx, mid_bytes)) {
        return GGML_STATUS_FAILED;
    }
    bctx->q8_1_valid = false;
    const uint64_t tmp_va = bctx->q8_1_scratch_va;
    bool is_q1 = false, is_q2 = false;
    spasm_kernel * k1 = cpy_select_direct_kernel(bctx, src0->type, mid_t, &is_q1);
    spasm_kernel * k2 = cpy_select_direct_kernel(bctx, mid_t, dst->type, &is_q2);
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

static enum ggml_status op_norm_f32_ex(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * norm_node,
    struct ggml_tensor * dst,
    spasm_kernel * kern,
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

    const bool can_2d =
        src0->ne[2] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    const bool use_rms_w32 = (kern == bctx->k_rms_norm_f32 && (ne00 <= 512u || (nrows <= 4u && ne00 <= 4096u)));
    spasm_kernel * dispatch_kern = use_rms_w32 ? bctx->k_rms_norm_f32_w32 : kern;
    const uint32_t wg_x = use_rms_w32 ? 128u : ((kern == bctx->k_rms_norm_f32) ? 256u : 32u);
    const uint32_t gx   = use_rms_w32 ? (((nrows + 3u) / 4u) * 128u) : (nrows * wg_x);

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        if (can_2d) {
            struct ka_rms_norm ka = {
                .ptr_src    = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst    = base_d + (uint64_t)i3 * dst->nb[3],
                .ne00       = ne00,
                .eps        = eps,
                .src_nb1    = (uint32_t)src0->nb[1],
                .dst_nb1    = (uint32_t)dst->nb[1],
                .inv_ne00   = inv_ne00,
                .src_nb2    = (uint32_t)src0->nb[2],
                .dst_nb2    = (uint32_t)dst->nb[2],
                .pad        = nrows,
                .post_scale = post_scale,
                .pad2       = {0u, 0u, 0u},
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
                .pad2       = {0u, 0u, 0u},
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

static enum ggml_status op_norm_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    spasm_kernel * kern
) {
    return op_norm_f32_ex(bctx, dst, dst, kern, 1.0f);
}

static enum ggml_status op_l2_norm_clip_f32(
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
        bctx, bctx->k_l2_norm_clip_f32,
        (uint32_t)dst->ne[1] * 32u, (uint32_t)dst->ne[2], 1u,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_inkling_conv_f32(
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
        bctx, bctx->k_inkling_conv_f32,
        gx, 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_inkling_ctrl_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * cur,
    const struct ggml_tensor * msg,
    const struct ggml_tensor * f_raw,
    const struct ggml_tensor * g_raw,
    struct ggml_tensor * dst
) {
    const uint64_t n = (uint64_t)ggml_nelements(dst);
    if (n == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    struct ka_inkling_ctrl ka = {
        .ptr_cur = tensor_va(cur),
        .ptr_msg = tensor_va(msg),
        .ptr_f   = tensor_va(f_raw),
        .ptr_g   = tensor_va(g_raw),
        .ptr_dst = tensor_va(dst),
        .n_elem  = (uint32_t)n,
        .pad     = {0u, 0u, 0u, 0u, 0u},
    };
    const uint32_t gx = (((uint32_t)n + 63u) / 64u) * 64u;
    return dispatch_async(
        bctx, bctx->k_inkling_ctrl_f32,
        gx, 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_situ_f32(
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
        .pad      = {0u, 0u, 0u},
    };
    const uint32_t gx = (((uint32_t)dst->ne[0] + 63u) / 64u) * 64u;
    return dispatch_async(
        bctx, bctx->k_situ_f32,
        gx, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_layernorm_f32(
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
                    bctx, bctx->k_norm_f32,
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
                    bctx, bctx->k_norm_f32,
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

static enum ggml_status op_rms_norm_mul(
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
    if (bctx->k_rms_norm_mul_q8_1_rdna35_w64 != NULL &&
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
                    bctx, bctx->k_rms_norm_mul_q8_1_rdna35_w64,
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
                bctx->q8_1_src_hi = base_d + (uint64_t)ggml_nbytes(dst);
                bctx->q8_1_k      = ne00;
                bctx->q8_1_n      = nrows;
                bctx->q8_1_ne12   = (uint32_t)src0->ne[2];
                bctx->q8_1_nb11   = (uint32_t)dst->nb[1];
                bctx->q8_1_nb12   = (uint32_t)dst->nb[2];
                return GGML_STATUS_SUCCESS;
            }
        }
    }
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
                .pad0     = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_rms_norm_mul_f32,
                nrows * 256u, (uint32_t)src0->ne[2], 1u,
                256u, 1u, 1u,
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
                .pad0     = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_rms_norm_mul_f32,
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

static enum ggml_status op_add_rms_norm_mul(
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
    if (bctx->k_add_rms_norm_mul_q8_1_rdna35_w64 != NULL &&
        !bctx->next_no_barrier &&
        nrows >= 1u && nrows <= 16u && add_node->ne[2] == 1 && add_node->ne[3] == 1 &&
        ne00 >= 256u && (ne00 % 32u) == 0u) {
        const size_t qs_bytes   = (size_t)nrows * (size_t)ne00;
        const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes   = (size_t)nrows * (size_t)(ne00 / 32u) * 8u;
        const size_t need_bytes = ds_off + ds_bytes;
        if (ensure_q8_1_scratch(bctx, need_bytes)) {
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
                bctx, bctx->k_add_rms_norm_mul_q8_1_rdna35_w64,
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
            bctx->q8_1_src_hi = base_no + (uint64_t)ggml_nbytes(norm_dst);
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
                bctx, bctx->k_add_rms_norm_mul_f32,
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
                bctx, bctx->k_add_rms_norm_mul_f32,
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

static enum ggml_status op_soft_max(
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

    const bool use_wg256 = (ne00 >= 256u && (uint64_t)nrows * 256u <= (uint64_t)UINT32_MAX);
    spasm_kernel * sm_kern = use_wg256 ? bctx->k_soft_max_f32_wg256 : bctx->k_soft_max_f32;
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

static enum ggml_status op_get_rows(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    spasm_kernel * kern = NULL;
    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:    kern = bctx->k_get_rows_f32;    break;
        case GGML_TYPE_F16:    kern = bctx->k_get_rows_f16;    break;
        case GGML_TYPE_BF16:   kern = bctx->k_get_rows_bf16;   break;
        case GGML_TYPE_Q8_0:   kern = bctx->k_get_rows_q8_0;   break;
        case GGML_TYPE_Q4_0:   kern = bctx->k_get_rows_q4_0;   break;
        case GGML_TYPE_Q4_1:   kern = bctx->k_get_rows_q4_1;   break;
        case GGML_TYPE_Q5_0:   kern = bctx->k_get_rows_q5_0;   break;
        case GGML_TYPE_Q5_1:   kern = bctx->k_get_rows_q5_1;   break;
        case GGML_TYPE_Q4_K:   kern = bctx->k_get_rows_q4_k;   break;
        case GGML_TYPE_Q5_K:   kern = bctx->k_get_rows_q5_k;   break;
        case GGML_TYPE_Q3_K:   kern = bctx->k_get_rows_q3_k;   break;
        case GGML_TYPE_Q2_K:   kern = bctx->k_get_rows_q2_k;   break;
        case GGML_TYPE_Q6_K:   kern = bctx->k_get_rows_q6_k;   break;
        case GGML_TYPE_IQ4_NL: kern = bctx->k_get_rows_iq4_nl; break;
        case GGML_TYPE_IQ4_XS: kern = bctx->k_get_rows_iq4_xs; break;
        case GGML_TYPE_MXFP4:  kern = bctx->k_get_rows_mxfp4;  break;
        case GGML_TYPE_NVFP4:  kern = bctx->k_get_rows_nvfp4;  break;
        case GGML_TYPE_Q1_0:    kern = bctx->k_get_rows_q1_0;    break;
        case GGML_TYPE_Q2_0:    kern = bctx->k_get_rows_q2_0;    break;
        case GGML_TYPE_TQ1_0:   kern = bctx->k_get_rows_tq1_0;   break;
        case GGML_TYPE_TQ2_0:   kern = bctx->k_get_rows_tq2_0;   break;
        case GGML_TYPE_IQ2_XXS: kern = bctx->k_get_rows_iq2_xxs; break;
        case GGML_TYPE_IQ2_XS:  kern = bctx->k_get_rows_iq2_xs;  break;
        case GGML_TYPE_IQ2_S:   kern = bctx->k_get_rows_iq2_s;   break;
        case GGML_TYPE_IQ3_XXS: kern = bctx->k_get_rows_iq3_xxs; break;
        case GGML_TYPE_IQ3_S:   kern = bctx->k_get_rows_iq3_s;   break;
        case GGML_TYPE_IQ1_S:   kern = bctx->k_get_rows_iq1_s;   break;
        case GGML_TYPE_IQ1_M:   kern = bctx->k_get_rows_iq1_m;   break;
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
            const bool use_vec = (ne00 >= 4096u && (ne00 % 4096u) == 0u);
            spasm_kernel * dk  = use_vec ? bctx->k_get_rows_f32_vec : kern;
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

static enum ggml_status op_set_rows(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_nelements(src0) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    spasm_kernel * kern = (dst->type == GGML_TYPE_F16)  ? bctx->k_set_rows_f32_f16
                        : (dst->type == GGML_TYPE_BF16) ? bctx->k_set_rows_f32_bf16
                        : (dst->type == GGML_TYPE_Q8_0) ? bctx->k_set_rows_f32_q8_0
                        : (dst->type == GGML_TYPE_Q4_0) ? bctx->k_set_rows_f32_q4_0
                        : (dst->type == GGML_TYPE_Q4_1) ? bctx->k_set_rows_f32_q4_1
                        : (dst->type == GGML_TYPE_Q5_0) ? bctx->k_set_rows_f32_q5_0
                        : (dst->type == GGML_TYPE_Q5_1) ? bctx->k_set_rows_f32_q5_1
                                                        : bctx->k_set_rows_f32_f32;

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
        if (!ensure_q8_1_scratch(bctx, f32_bytes)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        bctx->q8_1_valid = false;
        bctx->moe_tiles_valid = false;
        spasm_kernel * cvt_k = (src0->type == GGML_TYPE_F16) ? bctx->k_cpy_f16_f32 : bctx->k_cpy_bf16_f32;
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
        src0->ne[2] <= 65535 &&
        (src1->ne[1] == 1 || src1->ne[1] == src0->ne[2]) &&
        s_nb2 <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        const int64_t i12 = i3 % src1->ne[2];
        if (can_2d) {
            struct ka_set_rows ka = {
                .ptr_src = base_s + (uint64_t)i3  * s_nb3,
                .ptr_idx = base_i + (uint64_t)i12 * src1->nb[2],
                .ptr_dst = base_d + (uint64_t)i3  * dst->nb[3],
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
                nrows * 32u, (uint32_t)src0->ne[2], 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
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

static enum ggml_status op_swiglu(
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
        return dispatch_async(
            bctx, bctx->k_swiglu_f32,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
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
    const uint32_t grid_x = align_up_u32((uint32_t)nc, 64u);

    for (int64_t r = 0; r < nr; r++) {
        struct ka_swiglu ka = {
            .ptr_a = base_a + (uint64_t)r * nb_a1 + off_a,
            .ptr_b = base_b + (uint64_t)r * nb_b1 + off_b,
            .ptr_c = base_c + (uint64_t)r * nb_c1,
            .n     = (uint32_t)nc,
            .pad   = 0u,
        };
        enum ggml_status st = dispatch_async(
            bctx, bctx->k_swiglu_f32,
            grid_x, 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_glu_2d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    spasm_kernel * kern,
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
    const uint32_t grid_x  = align_up_u32((uint32_t)((nc + 3) / 4), 64u);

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
        enum ggml_status st = dispatch_async(
            bctx, kern,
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

static enum ggml_status op_glu_q8_1_r35(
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
        bctx, bctx->k_glu_q8_1_rdna35_w64,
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
    bctx->q8_1_glu_src_hi = base_c + (uint64_t)ggml_nbytes(dst);
    bctx->q8_1_glu_k      = nc;
    bctx->q8_1_glu_n      = (uint32_t)dst->ne[1];
    bctx->q8_1_glu_ne12   = (uint32_t)dst->ne[2];
    bctx->q8_1_glu_nb11   = (uint32_t)dst->nb[1];
    bctx->q8_1_glu_nb12   = (uint32_t)dst->nb[2];
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_glu_ext(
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
            bctx, bctx->k_glu_ext,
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

static enum ggml_status op_pad_f32(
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
    const uint32_t grid_x = align_up_u32((uint32_t)dst->ne[0], 64u);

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
            bctx, bctx->k_pad_f32,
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

static enum ggml_status op_fill(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float val = 0.0f;
    memcpy(&val, dst->op_params, sizeof(float));

    spasm_kernel * kern = (dst->type == GGML_TYPE_F16) ? bctx->k_fill_f16 : bctx->k_fill_f32;

    if (ggml_is_contiguous(dst)) {
        struct ka_fill ka = {
            .ptr_dst = tensor_va(dst),
            .n       = (uint32_t)n_elem,
            .val     = val,
            .pad     = {0, 0, 0, 0},
        };
        return dispatch_async(
            bctx, kern,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const uint64_t base_d = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)dst->ne[0];
    const uint32_t grid_x = align_up_u32(ne0, 64u);
    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                struct ka_fill ka = {
                    .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1] + (uint64_t)i2 * dst->nb[2] + (uint64_t)i3 * dst->nb[3],
                    .n       = ne0,
                    .val     = val,
                    .pad     = {0, 0, 0, 0},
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

static enum ggml_status op_gated_delta_net_ex(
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

    const bool use_prefill = (K == 1 && S_v == 128 && !kda && keep == 0 && n_tokens >= 16);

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
            const bool use_128_ext = (S_v == 128 && bctx->k_gdn_128_ext_f32 != NULL);
            enum ggml_status st = dispatch_async(
                bctx, use_128_ext ? bctx->k_gdn_128_ext_f32 : bctx->k_gdn_ext_f32,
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

    spasm_kernel * kern = use_prefill ? bctx->k_gdn_128_prefill_f32
                        : (S_v == 128) ? bctx->k_gdn_128_f32 : bctx->k_gdn_gen_f32;
    const uint32_t grid_x = use_prefill ? 512u : ((S_v == 128) ? 1024u : ((uint32_t)S_v * 32u));
    const uint16_t wg_x   = (S_v == 128) ? 128u : 32u;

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

static int fa_kv_type_id(enum ggml_type t) {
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

static enum ggml_status op_flash_attn_ext_ex(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    const struct ggml_tensor * fused_tkm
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
            bctx, bctx->k_flash_attn_large_d,
            nq * 32u, hq, b,
            32u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    if (use_gen_vec) {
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
            const uint32_t partial_bytes = (dv > 256u) ? 2064u : 1040u;
            const size_t need_bytes = (size_t)base_wgs * (size_t)n_splits * (size_t)partial_bytes;
            if (need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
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
                    bctx, bctx->k_flash_attn_gen_vec,
                    nq * n_splits * 128u, hq, b,
                    128u, 1u, 1u,
                    0u, &ka_sp, sizeof(ka_sp)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                struct ka_flash_attn_reduce ka_red = {
                    .ptr_partials  = bctx->q8_1_scratch_va,
                    .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                    .ptr_dst       = tensor_va(dst),
                    .dv            = dv,
                    .nq            = nq,
                    .hq            = hq,
                    .n_splits      = n_splits,
                    .partial_bytes = partial_bytes,
                    .flags         = flags,
                    .dst_nb1       = (uint32_t)dst->nb[1],
                    .dst_nb2       = (uint32_t)dst->nb[2],
                    .dst_nb3       = (uint32_t)dst->nb[3],
                    .pad           = 0u,
                };
                return dispatch_async(
                    bctx, bctx->k_flash_attn_split_reduce,
                    nq * 32u, hq, b,
                    32u, 1u, 1u,
                    0u, &ka_red, sizeof(ka_red)
                );
            }
        }
        return dispatch_async(
            bctx, bctx->k_flash_attn_gen_vec,
            nq * 128u, hq, b,
            128u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const uint32_t rk2 = ka.rk2;
    const uint32_t rv2 = ka.rv2;
    const uint32_t hkv = (rk2 > 0u) ? (hq / rk2) : 0u;

    /* Sparse-KV compacted gather WMMA path (RDNA 3.5, n_kv_max > 0, F16/Q8_0 KV, decode & prefill) */
    int32_t n_kv_max_i32 = 0;
    if (mask) {
        memcpy(&n_kv_max_i32, (const int32_t *)dst->op_params + 4, sizeof(int32_t));
    }
    const uint32_t n_kv_max = (mask && n_kv_max_i32 > 0) ? (uint32_t)n_kv_max_i32 : 0u;
    const uint32_t sparse_tiles_per_kv = (rk2 + 15u) / 16u;
    const uint64_t sparse_y_groups_64 = (uint64_t)nq * (uint64_t)hkv * (uint64_t)sparse_tiles_per_kv;
    const bool can_sparse_wmma =
        (bctx->k_fa_sparse_compact != NULL &&
         bctx->k_flash_attn_rdna35_sparse_wmma_256 != NULL &&
         bctx->k_flash_attn_rdna35_sparse_wmma_512 != NULL) &&
        mask != NULL && n_kv_max > 0u &&
        max_bias == 0.0f && logit_softcap == 0.0f && !has_bias &&
        mask->type == GGML_TYPE_F16 &&
        (uint32_t)mask->ne[0] == nkv && (uint32_t)mask->ne[1] >= nq && mask->ne[2] == 1 &&
        nkv >= 4096u && (uint64_t)nkv >= 2u * (uint64_t)n_kv_max &&
        !k_bf16 && !v_bf16 && !k_q4 && !v_q4 && !q_f16 &&
        rk2 == rv2 && rk2 >= 1u &&
        sparse_y_groups_64 > 0u && sparse_y_groups_64 <= 65535u && b <= 65535u &&
        dk <= 512u && dv <= 512u &&
        (dk % 16u == 0u) && (dv % 32u == 0u) &&
        (!k_q8 || (dk % 32u == 0u)) &&
        (!v_q8 || (dv % 32u == 0u)) &&
        ((uint64_t)nkv * k->nb[1] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nkv * v->nb[1] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nkv * 2u <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nq * q->nb[1] + (uint64_t)hq * q->nb[2] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)hq * dst->nb[1] + (uint64_t)nq * dst->nb[2] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nq * mask->nb[1] + (uint64_t)mask->ne[2] * mask->nb[2] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nq * 256u <= (uint64_t)UINT32_MAX);

    if (can_sparse_wmma) {
        spasm_kernel * sp_kern = need_512 ? bctx->k_flash_attn_rdna35_sparse_wmma_512 : bctx->k_flash_attn_rdna35_sparse_wmma_256;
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
        if (total_scratch_64 <= (64u << 20) && ensure_q8_1_scratch(bctx, (size_t)total_scratch_64)) {
            bctx->q8_1_valid = false;
            bctx->moe_tiles_valid = false;

            const uint64_t idx_va = bctx->q8_1_scratch_va;
            enum ggml_status st;
            struct ka_flash_attn ka_sp = ka;
            if (fused_tkm != NULL && bctx->k_fa_top_k_to_idx != NULL) {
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
                    .topk_nb1        = (uint32_t)top_k->nb[1],
                    .topk_nb2        = (uint32_t)top_k->nb[2],
                    .topk_nb3        = (uint32_t)top_k->nb[3],
                    .score_nb0       = score  ? (uint32_t)score->nb[0]  : 0u,
                    .score_nb1       = score  ? (uint32_t)score->nb[1]  : 0u,
                    .score_nb2       = score  ? (uint32_t)score->nb[2]  : 0u,
                    .score_nb3       = score  ? (uint32_t)score->nb[3]  : 0u,
                    .blk_nb0         = blocks ? (uint32_t)blocks->nb[0] : 0u,
                    .blk_nb1         = blocks ? (uint32_t)blocks->nb[1] : 0u,
                    .extra_nb0       = extra  ? (uint32_t)extra->nb[0]  : 0u,
                    .extra_nb1       = extra  ? (uint32_t)extra->nb[1]  : 0u,
                    .extra_nb2       = extra  ? (uint32_t)extra->nb[2]  : 0u,
                    .extra_nb3       = extra  ? (uint32_t)extra->nb[3]  : 0u,
                    .pad             = {0u, 0u},
                };
                st = dispatch_async(
                    bctx, bctx->k_fa_top_k_to_idx,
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
                    bctx, bctx->k_fa_sparse_compact,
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

                struct ka_flash_attn_reduce ka_red = {
                    .ptr_partials  = part_va,
                    .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                    .ptr_dst       = tensor_va(dst),
                    .dv            = dv,
                    .nq            = nq,
                    .hq            = hq,
                    .n_splits      = n_splits,
                    .partial_bytes = partial_bytes,
                    .flags         = flags,
                    .dst_nb1       = (uint32_t)dst->nb[1],
                    .dst_nb2       = (uint32_t)dst->nb[2],
                    .dst_nb3       = (uint32_t)dst->nb[3],
                    .pad           = 0u,
                };
                return dispatch_async(
                    bctx, bctx->k_flash_attn_split_reduce,
                    nq * 32u, hq, b,
                    32u, 1u, 1u,
                    0u, &ka_red, sizeof(ka_red)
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
        bctx->k_flash_attn_f16_rdna35_gqa2_vec != NULL &&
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
            const uint32_t partial_bytes = 1040u;
            const size_t need_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)g2_splits * (size_t)partial_bytes;
            if (g2_splits > 1u && need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                ka_g2.ptr_dst       = bctx->q8_1_scratch_va;
                ka_g2.flags        |= 64u;
                ka_g2.n_splits      = g2_splits;
                ka_g2.split_kv      = split_kv;
                ka_g2.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, bctx->k_flash_attn_f16_rdna35_gqa2_vec,
                    g2_splits * 64u, hkv, b,
                    64u, 1u, 1u,
                    0u, &ka_g2, sizeof(ka_g2)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                struct ka_flash_attn_reduce ka_red = {
                    .ptr_partials  = bctx->q8_1_scratch_va,
                    .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                    .ptr_dst       = tensor_va(dst),
                    .dv            = dv,
                    .nq            = nq,
                    .hq            = hq,
                    .n_splits      = g2_splits,
                    .partial_bytes = partial_bytes,
                    .flags         = flags,
                    .dst_nb1       = (uint32_t)dst->nb[1],
                    .dst_nb2       = (uint32_t)dst->nb[2],
                    .dst_nb3       = (uint32_t)dst->nb[3],
                    .pad           = 0u,
                };
                return dispatch_async(
                    bctx, bctx->k_flash_attn_split_reduce,
                    nq * 32u, hq, b,
                    32u, 1u, 1u,
                    0u, &ka_red, sizeof(ka_red)
                );
            }
        }
        return dispatch_async(
            bctx, bctx->k_flash_attn_f16_rdna35_gqa2_vec,
            64u, hkv, b,
            64u, 1u, 1u,
            0u, &ka_g2, sizeof(ka_g2)
        );
    }

    /* RDNA 3.5 native Wave64 GQA-8 2x-pipelined F16 & Q8_0 split-KV decode (rk2/rv2 multiples of 8, D=128/256) */
    const bool gqa8_f16_kv = !any_ext && bctx->k_flash_attn_f16_rdna35_gqa8_vec != NULL;
    const bool gqa8_q8_kv  = k_q8 && v_q8 && !k_bf16 && !v_bf16 && !k_q4 && !v_q4 &&
                             bctx->k_flash_attn_q8_0_rdna35_gqa8_vec != NULL;
    const bool can_fa_r35_gqa8 =
        (gqa8_f16_kv || gqa8_q8_kv) &&
        !has_bias && !q_f16 &&
        nq == 1u &&
        rk2 == 8u && rv2 == 8u &&
        ((flags & 8u) == 0u) &&
        (!mask || mask->ne[2] == 1) &&
        ((dk == 128u && dv == 128u) || (dk == 256u && dv == 256u)) &&
        hq >= 8u && (hq % 8u) == 0u && (hq / 8u) <= 65535u && b <= 65535u &&
        ((uint64_t)k->nb[1] * 8u + 512u <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)v->nb[1] * 8u + 512u <= (uint64_t)UINT32_MAX);

    if (can_fa_r35_gqa8) {
        spasm_kernel * g8_kern = gqa8_q8_kv
            ? bctx->k_flash_attn_q8_0_rdna35_gqa8_vec
            : bctx->k_flash_attn_f16_rdna35_gqa8_vec;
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
            const uint32_t partial_bytes = 1040u;
            const size_t need_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)g8_splits * (size_t)partial_bytes;
            if (g8_splits > 1u && need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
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

                struct ka_flash_attn_reduce ka_red = {
                    .ptr_partials  = bctx->q8_1_scratch_va,
                    .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                    .ptr_dst       = tensor_va(dst),
                    .dv            = dv,
                    .nq            = nq,
                    .hq            = hq,
                    .n_splits      = g8_splits,
                    .partial_bytes = partial_bytes,
                    .flags         = flags,
                    .dst_nb1       = (uint32_t)dst->nb[1],
                    .dst_nb2       = (uint32_t)dst->nb[2],
                    .dst_nb3       = (uint32_t)dst->nb[3],
                    .pad           = 0u,
                };
                return dispatch_async(
                    bctx, bctx->k_flash_attn_split_reduce,
                    nq * 32u, hq, b,
                    32u, 1u, 1u,
                    0u, &ka_red, sizeof(ka_red)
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

    /* RDNA 3.5 native Wave64 GQA-6 2x-pipelined Q8_0 (and D=128 F16) split-KV decode (1.0x K/V DRAM reads!) */
    const bool gqa6_f16_kv = !any_ext && dk == 128u && dv == 128u && bctx->k_flash_attn_f16_rdna35_gqa6_vec != NULL;
    const bool gqa6_q8_kv  = k_q8 && v_q8 && !k_bf16 && !v_bf16 && !k_q4 && !v_q4 &&
                             bctx->k_flash_attn_q8_0_rdna35_gqa6_vec != NULL;
    const bool can_fa_r35_gqa6 =
        (gqa6_f16_kv || gqa6_q8_kv) &&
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
        spasm_kernel * g6_kern = gqa6_q8_kv
            ? bctx->k_flash_attn_q8_0_rdna35_gqa6_vec
            : bctx->k_flash_attn_f16_rdna35_gqa6_vec;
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
            const uint32_t partial_bytes = 1040u;
            const size_t need_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)g6_splits * (size_t)partial_bytes;
            if (g6_splits > 1u && need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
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

                struct ka_flash_attn_reduce ka_red = {
                    .ptr_partials  = bctx->q8_1_scratch_va,
                    .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                    .ptr_dst       = tensor_va(dst),
                    .dv            = dv,
                    .nq            = nq,
                    .hq            = hq,
                    .n_splits      = g6_splits,
                    .partial_bytes = partial_bytes,
                    .flags         = flags,
                    .dst_nb1       = (uint32_t)dst->nb[1],
                    .dst_nb2       = (uint32_t)dst->nb[2],
                    .dst_nb3       = (uint32_t)dst->nb[3],
                    .pad           = 0u,
                };
                return dispatch_async(
                    bctx, bctx->k_flash_attn_split_reduce,
                    nq * 32u, hq, b,
                    32u, 1u, 1u,
                    0u, &ka_red, sizeof(ka_red)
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

    /* RDNA 3.5 native Wave64 GQA-3/2 2x-pipelined F16 & Q8_0 split-KV decode (nq=1, D=128/256, rk2=2/3/6) */
    const bool gqa3_f16_kv = !any_ext && !has_bias && bctx->k_flash_attn_f16_rdna35_gqa3_vec != NULL;
    const bool gqa3_q8_kv  = k_q8 && v_q8 && !k_bf16 && !v_bf16 && !k_q4 && !v_q4 &&
                             bctx->k_flash_attn_q8_0_rdna35_gqa3_vec != NULL;
    const bool can_fa_r35_gqa3 =
        (gqa3_f16_kv || gqa3_q8_kv) &&
        !q_f16 &&
        nq == 1u &&
        rk2 == rv2 && (rk2 == 3u || (rk2 == 2u && gqa3_q8_kv && !has_bias) || (rk2 == 6u && (gqa3_q8_kv || dk == 128u))) &&
        ((flags & 8u) == 0u) &&
        (!mask || mask->ne[2] == 1) &&
        ((dk == 128u && dv == 128u) || (dk == 256u && dv == 256u)) &&
        hkv > 0u && hkv <= 65535u && b <= 65535u &&
        ((uint64_t)k->nb[1] * 4u + 512u <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)v->nb[1] * 4u + 512u <= (uint64_t)UINT32_MAX);

    if (can_fa_r35_gqa3) {
        spasm_kernel * g3_kern = gqa3_q8_kv
            ? bctx->k_flash_attn_q8_0_rdna35_gqa3_vec
            : bctx->k_flash_attn_f16_rdna35_gqa3_vec;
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
            const uint32_t partial_bytes = 1040u;
            const size_t need_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)g3_splits * (size_t)partial_bytes;
            if (g3_splits > 1u && need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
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

                struct ka_flash_attn_reduce ka_red = {
                    .ptr_partials  = bctx->q8_1_scratch_va,
                    .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                    .ptr_dst       = tensor_va(dst),
                    .dv            = dv,
                    .nq            = nq,
                    .hq            = hq,
                    .n_splits      = g3_splits,
                    .partial_bytes = partial_bytes,
                    .flags         = flags,
                    .dst_nb1       = (uint32_t)dst->nb[1],
                    .dst_nb2       = (uint32_t)dst->nb[2],
                    .dst_nb3       = (uint32_t)dst->nb[3],
                    .pad           = 0u,
                };
                return dispatch_async(
                    bctx, bctx->k_flash_attn_split_reduce,
                    nq * 32u, hq, b,
                    32u, 1u, 1u,
                    0u, &ka_red, sizeof(ka_red)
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
        bctx->k_flash_attn_f16_rdna35_gqa4_vec != NULL &&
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
            const uint32_t partial_bytes = 1040u;
            const size_t need_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)g4_splits * (size_t)partial_bytes;
            if (g4_splits > 1u && need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                ka_g4.ptr_dst       = bctx->q8_1_scratch_va;
                ka_g4.flags        |= 64u;
                ka_g4.n_splits      = g4_splits;
                ka_g4.split_kv      = split_kv;
                ka_g4.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, bctx->k_flash_attn_f16_rdna35_gqa4_vec,
                    g4_splits * groups_per_kv * 64u, hkv, b,
                    64u, 1u, 1u,
                    0u, &ka_g4, sizeof(ka_g4)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                struct ka_flash_attn_reduce ka_red = {
                    .ptr_partials  = bctx->q8_1_scratch_va,
                    .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                    .ptr_dst       = tensor_va(dst),
                    .dv            = dv,
                    .nq            = nq,
                    .hq            = hq,
                    .n_splits      = g4_splits,
                    .partial_bytes = partial_bytes,
                    .flags         = flags,
                    .dst_nb1       = (uint32_t)dst->nb[1],
                    .dst_nb2       = (uint32_t)dst->nb[2],
                    .dst_nb3       = (uint32_t)dst->nb[3],
                    .pad           = 0u,
                };
                return dispatch_async(
                    bctx, bctx->k_flash_attn_split_reduce,
                    nq * 32u, hq, b,
                    32u, 1u, 1u,
                    0u, &ka_red, sizeof(ka_red)
                );
            }
        }
        return dispatch_async(
            bctx, bctx->k_flash_attn_f16_rdna35_gqa4_vec,
            groups_per_kv * 64u, hkv, b,
            64u, 1u, 1u,
            0u, &ka_g4, sizeof(ka_g4)
        );
    }

    /* High-GQA + query-token-folded WMMA split-KV path (nq=1..15, F16/Q8_0 KV, optional has_bias) */
    const uint32_t total_gqa_rows = nq * rk2;
    const uint32_t tiles_per_kv   = (total_gqa_rows + 15u) / 16u;
    const uint32_t n_wmma_y_groups = hkv * tiles_per_kv;
    const bool can_gqa_wmma =
        (bctx->k_flash_attn_gqa_wmma_256 != NULL && bctx->k_flash_attn_gqa_wmma_512 != NULL) &&
        !k_bf16 && !v_bf16 && !k_q4 && !v_q4 &&
        nq >= 1u && (nq <= 15u || (nq <= 32u && rk2 >= 8u)) &&
        rk2 == rv2 && rk2 >= 1u && (rk2 >= 2u || nq >= 2u) &&
        n_wmma_y_groups > 0u && n_wmma_y_groups <= 65535u && b <= 65535u &&
        dk <= 512u && dv <= 512u &&
        (dk % 16u == 0u) && (dv % 16u == 0u) &&
        (!k_q8 || (dk % 32u == 0u)) &&
        (!v_q8 || (dv % 32u == 0u)) &&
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
            bctx->k_flash_attn_rdna35_gqa_wmma_128 != NULL;
        const bool use_r35_f16_256 =
            !need_512 && !use_r35_128 && !any_ext && dk == 256u && dv == 256u &&
            bctx->k_flash_attn_f16_rdna35_gqa_wmma_256 != NULL;
        spasm_kernel * gqa_w_kern = need_512
            ? bctx->k_flash_attn_gqa_wmma_512
            : (use_r35_128 ? bctx->k_flash_attn_rdna35_gqa_wmma_128
                           : (use_r35_f16_256 ? bctx->k_flash_attn_f16_rdna35_gqa_wmma_256 : bctx->k_flash_attn_gqa_wmma_256));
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
            if (n_splits > 1u && need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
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

                struct ka_flash_attn_reduce ka_red = {
                    .ptr_partials  = bctx->q8_1_scratch_va,
                    .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                    .ptr_dst       = tensor_va(dst),
                    .dv            = dv,
                    .nq            = nq,
                    .hq            = hq,
                    .n_splits      = n_splits,
                    .partial_bytes = partial_bytes,
                    .flags         = flags,
                    .dst_nb1       = (uint32_t)dst->nb[1],
                    .dst_nb2       = (uint32_t)dst->nb[2],
                    .dst_nb3       = (uint32_t)dst->nb[3],
                    .pad           = 0u,
                };
                return dispatch_async(
                    bctx, bctx->k_flash_attn_split_reduce,
                    nq * 32u, hq, b,
                    32u, 1u, 1u,
                    0u, &ka_red, sizeof(ka_red)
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
        !k_bf16 && !v_bf16 && !k_q4 && !v_q4 &&
        nq >= 1u && nq <= 15u &&
        rk2 == rv2 && rk2 >= 4u &&
        n_q_groups > 0u && n_q_groups <= 65535u && b <= 65535u &&
        dk <= 512u && dv <= 512u &&
        (dk % 2u == 0u) && (dv % 2u == 0u) &&
        (!k_q8 || (dk % 32u == 0u)) &&
        (!v_q8 || (dv % 32u == 0u));

    const bool can_dequant_q8_kv =
        nq >= (bctx->has_wmma_rdna4 ? 64u : 16u) && (k_q8 || v_q8) &&
        !k_bf16 && !v_bf16 && !k_q4 && !v_q4 &&
        (!k_q8 || (dk % 32u == 0u && k->ne[2] <= 65535 && k->nb[1] <= (size_t)UINT32_MAX && k->nb[2] <= (size_t)UINT32_MAX)) &&
        (!v_q8 || (dv % 32u == 0u && v->ne[2] <= 65535 && v->nb[1] <= (size_t)UINT32_MAX && v->nb[2] <= (size_t)UINT32_MAX));

    const bool has_fa_wmma_r35 =
        bctx->k_flash_attn_rdna35_wmma_128 != NULL &&
        bctx->k_flash_attn_rdna35_wmma_256 != NULL &&
        bctx->k_flash_attn_rdna35_wmma_512 != NULL &&
        dk <= 512u && dv <= 512u &&
        !k_bf16 && !v_bf16 && !k_q4 && !v_q4;

    const bool can_wmma =
        (bctx->has_wmma_rdna4 || has_fa_wmma_r35) &&
        (dk <= 576u && dv <= 512u) &&
        (!need_576 || !any_ext || can_dequant_q8_kv) &&
        (nq >= 16u || (nq >= 2u && !can_gqa8 && (hq * b >= 16u || nq >= 4u))) &&
        (dk % 16u == 0u) && (dv % 16u == 0u) &&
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
        bool use_f16_wmma = !any_ext;
        if (can_dequant_q8_kv) {
            const bool k_eq_v = k_q8 && v_q8 &&
                tensor_va(k) == tensor_va(v) &&
                dk == dv &&
                k->ne[2] == v->ne[2] && k->ne[3] == v->ne[3] &&
                k->nb[1] == v->nb[1] && k->nb[2] == v->nb[2] && k->nb[3] == v->nb[3];
            const uint64_t k_f16_nb2 = (uint64_t)dk * (uint64_t)nkv * 2u;
            const uint64_t k_f16_nb3 = k_f16_nb2 * (uint64_t)k->ne[2];
            const uint64_t v_f16_nb2 = (uint64_t)dv * (uint64_t)nkv * 2u;
            const uint64_t v_f16_nb3 = v_f16_nb2 * (uint64_t)v->ne[2];
            const uint64_t k_bytes   = k_q8 ? (k_f16_nb3 * (uint64_t)k->ne[3]) : 0u;
            const uint64_t v_off     = (k_bytes + 255u) & ~(uint64_t)255u;
            const uint64_t v_bytes   = (v_q8 && !k_eq_v) ? (v_f16_nb3 * (uint64_t)v->ne[3]) : 0u;
            const uint64_t need_bytes = v_off + v_bytes;
            const uint64_t max_dequant_bytes = bctx->has_wmma_rdna4 ? (640u << 20) : (1280u << 20);
            if (need_bytes > 0u && need_bytes <= max_dequant_bytes &&
                (!k_q8 || (k_f16_nb3 <= (uint64_t)UINT32_MAX && (uint64_t)nkv * 64u <= (uint64_t)UINT32_MAX)) &&
                (!v_q8 || (v_f16_nb3 <= (uint64_t)UINT32_MAX && (uint64_t)nkv * 64u <= (uint64_t)UINT32_MAX)) &&
                ensure_q8_1_scratch(bctx, (size_t)need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                const bool saved_nb = bctx->next_no_barrier;
                bool dispatched_any = false;
                if (k_q8) {
                    const uint32_t k_blks = dk / 32u;
                    const uint32_t k_gy   = (k_blks + 15u) / 16u;
                    const uint64_t dst_k  = bctx->q8_1_scratch_va;
                    for (int64_t i3 = 0; i3 < k->ne[3]; i3++) {
                        struct ka_cpy cka = {
                            .ptr_src = tensor_va(k) + (uint64_t)i3 * (uint64_t)k->nb[3],
                            .ptr_dst = dst_k + (uint64_t)i3 * k_f16_nb3,
                            .n       = k_blks,
                            .src_nb0 = 0u,
                            .dst_nb0 = 0u,
                            .src_nb1 = (uint32_t)k->nb[1],
                            .dst_nb1 = dk * 2u,
                            .src_nb2 = (uint32_t)k->nb[2],
                            .dst_nb2 = (uint32_t)k_f16_nb2,
                            .pad     = {0u, 0u, 0u, 0u, 0u},
                        };
                        bctx->next_no_barrier = dispatched_any ? true : saved_nb;
                        enum ggml_status st = dispatch_async(
                            bctx, bctx->k_cpy_q8_0_f16,
                            nkv * 64u, k_gy, (uint32_t)k->ne[2],
                            64u, 1u, 1u,
                            0u, &cka, sizeof(cka)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                        dispatched_any = true;
                    }
                    ka.ptr_k  = dst_k;
                    ka.k_nb1  = dk * 2u;
                    ka.k_nb2  = (uint32_t)k_f16_nb2;
                    ka.k_nb3  = (uint32_t)k_f16_nb3;
                    ka.flags &= ~16u;
                }
                if (k_eq_v) {
                    ka.ptr_v  = ka.ptr_k;
                    ka.v_nb1  = ka.k_nb1;
                    ka.v_nb2  = ka.k_nb2;
                    ka.v_nb3  = ka.k_nb3;
                    ka.flags &= ~32u;
                } else if (v_q8) {
                    const uint32_t v_blks = dv / 32u;
                    const uint32_t v_gy   = (v_blks + 15u) / 16u;
                    const uint64_t dst_v  = bctx->q8_1_scratch_va + v_off;
                    for (int64_t i3 = 0; i3 < v->ne[3]; i3++) {
                        struct ka_cpy cka = {
                            .ptr_src = tensor_va(v) + (uint64_t)i3 * (uint64_t)v->nb[3],
                            .ptr_dst = dst_v + (uint64_t)i3 * v_f16_nb3,
                            .n       = v_blks,
                            .src_nb0 = 0u,
                            .dst_nb0 = 0u,
                            .src_nb1 = (uint32_t)v->nb[1],
                            .dst_nb1 = dv * 2u,
                            .src_nb2 = (uint32_t)v->nb[2],
                            .dst_nb2 = (uint32_t)v_f16_nb2,
                            .pad     = {0u, 0u, 0u, 0u, 0u},
                        };
                        bctx->next_no_barrier = dispatched_any ? true : saved_nb;
                        enum ggml_status st = dispatch_async(
                            bctx, bctx->k_cpy_q8_0_f16,
                            nkv * 64u, v_gy, (uint32_t)v->ne[2],
                            64u, 1u, 1u,
                            0u, &cka, sizeof(cka)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                        dispatched_any = true;
                    }
                    ka.ptr_v  = dst_v;
                    ka.v_nb1  = dv * 2u;
                    ka.v_nb2  = (uint32_t)v_f16_nb2;
                    ka.v_nb3  = (uint32_t)v_f16_nb3;
                    ka.flags &= ~32u;
                }
                bctx->next_no_barrier = false;
                use_f16_wmma = true;
            }
        }
        spasm_kernel * kern;
        if (!bctx->has_wmma_rdna4) {
            /* Native RDNA 3.5 WMMA FA kernels handle F16, Q8_0, and mixed F16/Q8_0 KV directly on the fly */
            kern = need_512
                ? bctx->k_flash_attn_rdna35_wmma_512
                : ((dk <= 128u && dv <= 128u)
                    ? bctx->k_flash_attn_rdna35_wmma_128
                    : bctx->k_flash_attn_rdna35_wmma_256);
        } else if (!use_f16_wmma) {
            if (need_576) {
                /* Fallback if scratch alloc failed for dk>512 */
                kern = NULL;
            } else if (need_512) {
                kern = bctx->k_flash_attn_q8_0_wmma_512;
            } else if (dk <= 128u && dv <= 128u) {
                kern = bctx->k_flash_attn_q8_0_wmma_128;
            } else {
                kern = bctx->k_flash_attn_q8_0_wmma_256;
            }
        } else {
            if (need_576) {
                kern = bctx->k_flash_attn_f16_wmma_576;
            } else if (need_512) {
                kern = bctx->k_flash_attn_f16_wmma_512;
            } else if (dk <= 128u && dv <= 128u) {
                kern = bctx->k_flash_attn_f16_wmma_128;
            } else {
                kern = bctx->k_flash_attn_f16_wmma_256;
            }
        }
        if (kern != NULL) {
            uint32_t wg_x = 128u;
            uint32_t q_tiles = need_512 ? ((nq + 31u) / 32u) : ((nq + 63u) / 64u);
            if (kern == bctx->k_flash_attn_f16_wmma_256) {
                wg_x = 32u;
                q_tiles = (nq + 15u) / 16u;
            } else if (kern == bctx->k_flash_attn_f16_wmma_512 || kern == bctx->k_flash_attn_rdna35_wmma_512) {
                wg_x = 64u;
                q_tiles = (nq + 15u) / 16u;
            }
            if (kern == bctx->k_flash_attn_rdna35_wmma_128) {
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
        spasm_kernel * gqa_kern;
        uint32_t gqa_bkv;
        if (need_512) {
            gqa_kern = bctx->k_flash_attn_gqa8_vec_512;
            gqa_bkv = 8u;
        } else if (dk <= 64u && dv <= 64u) {
            gqa_kern = bctx->k_flash_attn_gqa8_vec_64;
            gqa_bkv = 32u;
        } else if (dk <= 128u && dv <= 128u) {
            gqa_kern = bctx->k_flash_attn_gqa8_vec_128;
            gqa_bkv = 16u;
        } else {
            gqa_kern = bctx->k_flash_attn_gqa8_vec;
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
            if (gqa_splits > 1u && need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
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
                    struct ka_flash_attn_reduce ka_red = {
                        .ptr_partials  = bctx->q8_1_scratch_va + (uint64_t)qi * (uint64_t)slice_bytes,
                        .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                        .ptr_dst       = tensor_va(dst) + (uint64_t)qi * (uint64_t)dst->nb[2],
                        .dv            = dv,
                        .nq            = 1u,
                        .hq            = hq,
                        .n_splits      = gqa_splits,
                        .partial_bytes = partial_bytes,
                        .flags         = flags,
                        .dst_nb1       = (uint32_t)dst->nb[1],
                        .dst_nb2       = (uint32_t)dst->nb[2],
                        .dst_nb3       = (uint32_t)dst->nb[3],
                        .pad           = 0u,
                    };
                    bctx->next_no_barrier = (qi > 0u);
                    enum ggml_status st = dispatch_async(
                        bctx, bctx->k_flash_attn_split_reduce,
                        32u, hq, b,
                        32u, 1u, 1u,
                        0u, &ka_red, sizeof(ka_red)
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
        bctx->k_flash_attn_f16_rdna35_vec != NULL &&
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
            const uint32_t partial_bytes = 1040u;
            const size_t need_bytes = (size_t)r35_base_wgs * (size_t)r35_splits * (size_t)partial_bytes;
            if (r35_splits > 1u && need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                struct ka_flash_attn ka_sp = ka_r35;
                ka_sp.ptr_dst       = bctx->q8_1_scratch_va;
                ka_sp.flags        |= 64u;
                ka_sp.n_splits      = r35_splits;
                ka_sp.split_kv      = split_kv;
                ka_sp.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, bctx->k_flash_attn_f16_rdna35_vec,
                    nq * r35_splits * 64u, hq, b,
                    64u, 1u, 1u,
                    0u, &ka_sp, sizeof(ka_sp)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                struct ka_flash_attn_reduce ka_red = {
                    .ptr_partials  = bctx->q8_1_scratch_va,
                    .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                    .ptr_dst       = tensor_va(dst),
                    .dv            = dv,
                    .nq            = nq,
                    .hq            = hq,
                    .n_splits      = r35_splits,
                    .partial_bytes = partial_bytes,
                    .flags         = flags,
                    .dst_nb1       = (uint32_t)dst->nb[1],
                    .dst_nb2       = (uint32_t)dst->nb[2],
                    .dst_nb3       = (uint32_t)dst->nb[3],
                    .pad           = 0u,
                };
                return dispatch_async(
                    bctx, bctx->k_flash_attn_split_reduce,
                    nq * 32u, hq, b,
                    32u, 1u, 1u,
                    0u, &ka_red, sizeof(ka_red)
                );
            }
        }
        return dispatch_async(
            bctx, bctx->k_flash_attn_f16_rdna35_vec,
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
        if (need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
            bctx->q8_1_valid = false;
            bctx->moe_tiles_valid = false;
            const uint32_t split_kv = (nkv + n_splits - 1u) / n_splits;
            struct ka_flash_attn ka_sp = ka;
            ka_sp.ptr_dst       = bctx->q8_1_scratch_va;
            ka_sp.flags        |= 64u;
            ka_sp.n_splits      = n_splits;
            ka_sp.split_kv      = split_kv;
            ka_sp.partial_bytes = partial_bytes;

            spasm_kernel * sp_kern = need_512
                ? bctx->k_flash_attn_q8_0_vec_512
                : bctx->k_flash_attn_q8_0_vec;
            enum ggml_status st = dispatch_async(
                bctx, sp_kern,
                nq * n_splits * 128u, hq, b,
                128u, 1u, 1u,
                0u, &ka_sp, sizeof(ka_sp)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }

            struct ka_flash_attn_reduce ka_red = {
                .ptr_partials  = bctx->q8_1_scratch_va,
                .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                .ptr_dst       = tensor_va(dst),
                .dv            = dv,
                .nq            = nq,
                .hq            = hq,
                .n_splits      = n_splits,
                .partial_bytes = partial_bytes,
                .flags         = flags,
                .dst_nb1       = (uint32_t)dst->nb[1],
                .dst_nb2       = (uint32_t)dst->nb[2],
                .dst_nb3       = (uint32_t)dst->nb[3],
                .pad           = 0u,
            };
            return dispatch_async(
                bctx, bctx->k_flash_attn_split_reduce,
                nq * 32u, hq, b,
                32u, 1u, 1u,
                0u, &ka_red, sizeof(ka_red)
            );
        }
    }

    spasm_kernel * vec_kern = need_512
        ? bctx->k_flash_attn_q8_0_vec_512
        : ((any_ext || has_bias) ? bctx->k_flash_attn_q8_0_vec : bctx->k_flash_attn_f16_vec);
    return dispatch_async(
        bctx, vec_kern,
        nq * 128u, hq, b,
        128u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_ssm_conv_ex(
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
            bctx, bctx->k_ssm_conv_f32_tiled,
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
            bctx, bctx->k_ssm_conv_f32,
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
                bctx, bctx->k_ssm_conv_f32,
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

static enum ggml_status op_ssm_conv(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    return op_ssm_conv_ex(bctx, dst, dst, false);
}

static enum ggml_status op_rope_ext(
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
            enum ggml_status st = dispatch_async(bctx, bctx->k_rope_ext, n_head * 32u, (uint32_t)chunk, 1u, 32u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_rope(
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
        src0->ne[2] <= 65535 &&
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
                struct ka_mrope ka = {
                    .ptr_src         = base_s + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst         = base_d + (uint64_t)i3 * dst->nb[3],
                    .ptr_pos         = base_p,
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
                    bctx, bctx->k_mrope_f32,
                    n_head * 32u, (uint32_t)src0->ne[2], 1u,
                    32u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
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
                    bctx, bctx->k_mrope_f32,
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
            struct ka_rope ka = {
                .ptr_src       = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst       = base_d + (uint64_t)i3 * dst->nb[3],
                .ptr_pos       = base_p,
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
                bctx, bctx->k_rope_f32,
                n_head * 32u, (uint32_t)src0->ne[2], 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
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
                bctx, bctx->k_rope_f32,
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

static enum ggml_status op_rope_fused(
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

    spasm_kernel * kern = NULL;
    uint32_t dst_nb1 = 0u;
    uint32_t dst_nb2 = 0u;
    uint32_t lds_bytes = 0u;
    if (!is_set_rows) {
        kern = is_mrope ? bctx->k_rms_norm_mul_mrope_f32 : bctx->k_rms_norm_mul_rope_f32;
        dst_nb1 = (uint32_t)dst->nb[1];
        dst_nb2 = (uint32_t)dst->nb[2];
    } else if (dst->type == GGML_TYPE_F16) {
        kern = is_mrope ? bctx->k_mrope_set_rows_f16 : bctx->k_rope_set_rows_f16;
        dst_nb1 = (uint32_t)dst->nb[1];
        dst_nb2 = ne0 * 2u;
    } else {
        kern = is_mrope ? bctx->k_mrope_set_rows_q8_0 : bctx->k_rope_set_rows_q8_0;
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

static enum ggml_status op_clamp_f32(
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
        return dispatch_async(
            bctx, bctx->k_clamp_f32,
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
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_clamp_f32,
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
                enum ggml_status st = dispatch_async(
                    bctx, bctx->k_clamp_f32,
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

static enum ggml_status op_repeat(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    spasm_kernel * kern = NULL;
    if (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_I32) {
        kern = bctx->k_repeat_f32;
    } else if (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16 || dst->type == GGML_TYPE_I16) {
        kern = bctx->k_repeat_b16;
    } else {
        return GGML_STATUS_FAILED;
    }

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t dst_ne0 = (uint32_t)dst->ne[0];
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

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const int64_t i03 = i3 % src0->ne[3];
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
                bctx, bctx->k_sum_rows_f32,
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
                bctx, bctx->k_sum_rows_f32,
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

static enum ggml_status op_sum_rows_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    return op_sum_rows_f32_scaled(bctx, dst, 1.0f);
}

static enum ggml_status op_mean_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    return op_sum_rows_f32_scaled(bctx, dst, 1.0f / (float)src0->ne[0]);
}

static enum ggml_status op_sum_all(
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
        bctx, bctx->k_sum_all,
        256u, 1u, 1u,
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_argmax_f32(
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
        bctx, bctx->k_argmax_f32,
        (uint32_t)src0->ne[1] * 256u, 1u, 1u,
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_count_equal_i32(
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
        bctx, bctx->k_count_equal_i32,
        256u, 1u, 1u,
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_top_k_mask(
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
        bctx, bctx->k_top_k_mask,
        (uint32_t)dst->ne[1] * 256u, (uint32_t)dst->ne[2], (uint32_t)dst->ne[3],
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_diag(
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
                    bctx, bctx->k_diag,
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

static enum ggml_status op_roll_f32(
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
            bctx, bctx->k_roll_f32,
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

static enum ggml_status op_set(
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
    spasm_kernel * cpy_k = (elem_sz == 2u) ? bctx->k_cpy_b16_b16 : bctx->k_cpy_f32_f32;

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

static enum ggml_status op_acc_f32(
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
            bctx, bctx->k_cpy_f32_f32,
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
        bctx, bctx->k_binop_4d,
        align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_out_prod(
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
                    bctx, bctx->k_out_prod,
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

static enum ggml_status op_ssm_scan_f32(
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
        bctx, bctx->k_ssm_scan_f32,
        (uint32_t)nr * 32u, (uint32_t)nh, (uint32_t)ns,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_tri(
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
                    bctx, bctx->k_tri,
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

static enum ggml_status op_cumsum_f32(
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
                bctx, bctx->k_cumsum_f32,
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

static enum ggml_status op_solve_tri_f32(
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
        bctx, bctx->k_solve_tri_f32,
        align_up_u32((uint32_t)src1->ne[0], 64u), (uint32_t)dst->ne[2], (uint32_t)dst->ne[3],
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_rwkv_wkv6_f32(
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
        bctx, bctx->k_rwkv_wkv6_f32,
        (uint32_t)S * 32u, (uint32_t)HEADS, (uint32_t)n_seqs,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_gla_f32(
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
        bctx, bctx->k_gla_f32,
        (uint32_t)S * 32u, (uint32_t)HEADS, (uint32_t)n_seqs,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_rwkv_wkv7_f32(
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
        bctx, bctx->k_rwkv_wkv7_f32,
        (uint32_t)S * 32u, (uint32_t)HEADS, (uint32_t)n_seqs,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_dsv4_hc_comb_f32(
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
    return dispatch_async(bctx, bctx->k_dsv4_hc_comb_f32, gx, 1u, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
}

static enum ggml_status op_dsv4_hc_pre_f32(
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
    if (bctx->k_dsv4_hc_pre_q8_1_rdna35_w64 != NULL &&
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
                bctx, bctx->k_dsv4_hc_pre_q8_1_rdna35_w64,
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
            bctx->q8_1_src_hi = base_d + (uint64_t)ggml_nbytes(dst);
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_dsv4_hc_pre_f32, gx, (uint32_t)chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_dsv4_hc_post_f32_ex(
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_dsv4_hc_post_f32, gx, (uint32_t)hc, (uint32_t)chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_dsv4_hc_post_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    return op_dsv4_hc_post_f32_ex(bctx, dst, NULL, 1.0f, false);
}

static int lightning_indexer_k_type(enum ggml_type t) {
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

static enum ggml_status op_lightning_indexer_ex(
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
    const uint64_t base_k = is_indexed ? tensor_va(k_override) : tensor_va(k);
    const uint32_t eff_nbk2 = is_indexed ? (uint32_t)k_override->nb[1] : (uint32_t)k->nb[2];
    const uint32_t eff_nbk3 = is_indexed ? 0u : (uint32_t)k->nb[3];
    const uint64_t ptr_ids  = is_indexed ? tensor_va(ids_override) : 0u;
    const uint64_t base_w = tensor_va(w);
    const uint64_t base_m = tensor_va(m);
    const uint64_t base_d = tensor_va(dst);

    spasm_kernel * li_wmma = bctx->has_wmma_rdna4
        ? bctx->k_lightning_indexer_wmma
        : bctx->k_lightning_indexer_rdna35_wmma;
    if (!is_indexed && li_wmma != NULL && (eff_k_type == GGML_TYPE_F16 || eff_k_type == GGML_TYPE_F32) && n_embd == 128 && n_tokens >= 4 &&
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

    /* RDNA 3.5 native Wave64 Zero-LDS decode/verify path (n_embd == 128, n_head <= 4, F32/F16/BF16/Q8_0, contiguous or indexed) */
    if (bctx->k_lightning_indexer_rdna35_vec != NULL &&
        n_embd == 128 && n_head >= 1 && n_head <= 4 &&
        (eff_k_type == GGML_TYPE_F32 || eff_k_type == GGML_TYPE_F16 || eff_k_type == GGML_TYPE_BF16 || eff_k_type == GGML_TYPE_Q8_0) &&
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
                enum ggml_status st = dispatch_async(bctx, bctx->k_lightning_indexer_rdna35_vec, gx, (uint32_t)chunk, (uint32_t)n_stream, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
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
                enum ggml_status st = dispatch_async(bctx, bctx->k_lightning_indexer_rdna35_vec, gx, (uint32_t)chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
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
            enum ggml_status st = dispatch_async(bctx, bctx->k_lightning_indexer, (uint32_t)n_kv * 32u, (uint32_t)chunk, (uint32_t)n_stream, 32u, 1u, 1u, 2064u, &ka, sizeof(ka));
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
            enum ggml_status st = dispatch_async(bctx, bctx->k_lightning_indexer, (uint32_t)n_kv * 32u, (uint32_t)chunk, 1u, 32u, 1u, 1u, 2064u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_im2col(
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
            return dispatch_async(bctx, bctx->k_im2col_1d_flat, align_up_u32(total_x, 64u), (uint32_t)slow, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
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
            enum ggml_status st = dispatch_async(bctx, bctx->k_im2col, gx, (uint32_t)ow_chunk, (uint32_t)OH, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_im2col_3d(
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
                enum ggml_status st = dispatch_async(bctx, bctx->k_im2col, gx, (uint32_t)ow_chunk, (uint32_t)OH, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_col2im_1d(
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_col2im_1d, gx, (uint32_t)oc_chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_conv_2d(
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
            enum ggml_status st = dispatch_async(bctx, bctx->k_conv_nd, gx, (uint32_t)dst_h, (uint32_t)oc_chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_conv_3d(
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
                enum ggml_status st = dispatch_async(bctx, bctx->k_conv_nd, gx, (uint32_t)dst_h, (uint32_t)oc_chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_conv_2d_dw(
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
            enum ggml_status st = dispatch_async(bctx, bctx->k_conv_2d_dw, gx, (uint32_t)dst_h, (uint32_t)c_chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_conv_transpose_1d(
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_conv_transpose_nd, gx, 1u, (uint32_t)oc_chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_conv_transpose_2d(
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
            enum ggml_status st = dispatch_async(bctx, bctx->k_conv_transpose_nd, gx, (uint32_t)Dh, (uint32_t)oc_chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_pool_1d(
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_pool_nd, gx, 1u, (uint32_t)chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_pool_2d(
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_pool_nd, gx, (uint32_t)OH, (uint32_t)chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_group_norm_f32(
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_group_norm_f32, (uint32_t)n_groups * 256u, (uint32_t)chunk, 1u, 256u, 1u, 1u, 32u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_upscale_f32(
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
            enum ggml_status st = dispatch_async(bctx, bctx->k_upscale_f32, gx, (uint32_t)ne1, (uint32_t)chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_pad_reflect_1d_f32(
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
                enum ggml_status st = dispatch_async(bctx, bctx->k_pad_reflect_1d_f32, gx, (uint32_t)c1, (uint32_t)c2, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_timestep_embedding_f32(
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_timestep_embedding_f32, gx, (uint32_t)chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_get_rows_back(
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_get_rows_back, gx, (uint32_t)chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_repeat_back_f32(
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
                enum ggml_status st = dispatch_async(bctx, bctx->k_repeat_back_f32, gx, (uint32_t)c1, (uint32_t)c2, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_silu_back(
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
    const uint32_t gx = (uint32_t)(((nc + 63) / 64) * 64);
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_silu_back, gx, (uint32_t)chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_rms_norm_back_f32(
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
            enum ggml_status st = dispatch_async(bctx, bctx->k_rms_norm_back_f32, (uint32_t)ne1 * 256u, (uint32_t)chunk, 1u, 256u, 1u, 1u, 64u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_soft_max_back_f32(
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_soft_max_back_f32, (uint32_t)chunk * 256u, 1u, 1u, 256u, 1u, 1u, 32u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_cross_entropy_loss_f32(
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
        return dispatch_async(bctx, bctx->k_ce_loss_row_f32, 256u, 1u, 1u, 256u, 1u, 1u, 32u, &ka, sizeof(ka));
    }

    if (!ensure_q8_1_scratch(bctx, (size_t)nr * sizeof(float))) {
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_ce_loss_row_f32, (uint32_t)chunk * 256u, 1u, 1u, 256u, 1u, 1u, 32u, &ka, sizeof(ka));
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
    return dispatch_async(bctx, bctx->k_sum_all, 256u, 1u, 1u, 256u, 1u, 1u, 0u, &ka2, sizeof(ka2));
}

static enum ggml_status op_cross_entropy_loss_back_f32(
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
        enum ggml_status st = dispatch_async(bctx, bctx->k_ce_loss_back_f32, (uint32_t)chunk * 256u, 1u, 1u, 256u, 1u, 1u, 32u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_opt_step_adamw_f32(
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
                enum ggml_status st = dispatch_async(bctx, bctx->k_opt_step_adamw_f32, gx, (uint32_t)c1, (uint32_t)c2, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_opt_step_sgd_f32(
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
                enum ggml_status st = dispatch_async(bctx, bctx->k_opt_step_sgd_f32, gx, (uint32_t)c1, (uint32_t)c2, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_add_id_f32(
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
                bctx, bctx->k_add_id_f32,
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

static enum ggml_status op_argsort_f32(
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
        if (!ensure_q8_1_scratch(bctx, scratch_bytes)) {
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
                        bctx, bctx->k_argsort_bitonic_local4096,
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
                                bctx, bctx->k_argsort_bitonic_step,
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
                            bctx, bctx->k_argsort_bitonic_local4096,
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

    const uint32_t lds_bytes = n_pad * 8u;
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
                bctx, bctx->k_argsort_f32,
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
                bctx, bctx->k_argsort_f32,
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

static enum ggml_status op_arange_f32(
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
    return dispatch_async(
        bctx, bctx->k_arange_f32,
        align_up_u32((uint32_t)n, 64u), 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_top_k_f32(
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
                        bctx, bctx->k_top_k_stage1,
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
                            bctx, bctx->k_top_k_stage1,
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
        if (ensure_q8_1_scratch(bctx, need_bytes)) {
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
                        bctx, bctx->k_top_k_stage1,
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
                        bctx, bctx->k_top_k_stage2,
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
                            bctx, bctx->k_top_k_stage1,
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
                            bctx, bctx->k_top_k_stage2,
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
    if (bctx->k_top_k_mwg_hist && bctx->k_top_k_mwg_scan &&
        bctx->k_top_k_mwg_filter && bctx->k_top_k_mwg_finish &&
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
                bctx, bctx->k_top_k_mwg_hist,
                n_wg * 256u, 1u, 1u,
                256u, 1u, 1u,
                8192u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            st = dispatch_async(
                bctx, bctx->k_top_k_mwg_scan,
                256u, 1u, 1u,
                256u, 1u, 1u,
                320u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            st = dispatch_async(
                bctx, bctx->k_top_k_mwg_filter,
                n_wg * 256u, 1u, 1u,
                256u, 1u, 1u,
                32u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            return dispatch_async(
                bctx, bctx->k_top_k_mwg_finish,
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
                    bctx, bctx->k_top_k_radix_f32,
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
                        bctx, bctx->k_top_k_radix_f32,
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
                bctx, bctx->k_cpy_f32_f32,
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
                    bctx, bctx->k_cpy_f32_f32,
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

static spasm_kernel * select_mmid_wmma32_kernel(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * as,
    const struct ggml_tensor * b,
    const struct ggml_tensor * ids,
    const struct ggml_tensor * dst,
    int64_t * out_max_tiles
) {
    if (!bctx->has_wmma_mm) {
        return NULL;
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

    spasm_kernel * kern = NULL;
    switch (as->type) {
        case GGML_TYPE_Q8_0:   kern = bctx->k_mul_mat_id_q8_0_wmma32;   break;
        case GGML_TYPE_Q4_0:   kern = bctx->k_mul_mat_id_q4_0_wmma32;   break;
        case GGML_TYPE_Q5_0:   kern = bctx->k_mul_mat_id_q5_0_wmma32;   break;
        case GGML_TYPE_IQ4_NL: kern = bctx->k_mul_mat_id_iq4_nl_wmma32; break;
        case GGML_TYPE_MXFP4:  kern = bctx->k_mul_mat_id_mxfp4_wmma32;  break;
        case GGML_TYPE_NVFP4:
            if ((K % 64) == 0) kern = bctx->k_mul_mat_id_nvfp4_wmma32;
            break;
        case GGML_TYPE_Q4_K:
            if ((K % 256) == 0) kern = bctx->k_mul_mat_id_q4_k_wmma32;
            break;
        case GGML_TYPE_Q5_K:
            if ((K % 256) == 0) kern = bctx->k_mul_mat_id_q5_k_wmma32;
            break;
        case GGML_TYPE_Q2_K:
            if ((K % 256) == 0) kern = bctx->k_mul_mat_id_q2_k_wmma32;
            break;
        case GGML_TYPE_Q3_K:
            if ((K % 256) == 0) kern = bctx->k_mul_mat_id_q3_k_wmma32;
            break;
        case GGML_TYPE_Q6_K:
            if ((K % 256) == 0) kern = bctx->k_mul_mat_id_q6_k_wmma32;
            break;
        case GGML_TYPE_IQ4_XS:
            if ((K % 256) == 0) kern = bctx->k_mul_mat_id_iq4_xs_wmma32;
            break;
        default:
            break;
    }
    if (kern && out_max_tiles) {
        *out_max_tiles = max_tiles;
    }
    return kern;
}

static spasm_kernel * select_mmid_f32_decode_kernel(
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
    if (select_mmid_wmma32_kernel(bctx, as, b, ids, dst, NULL) != NULL) {
        return NULL;
    }
    const int64_t total_pairs = n_tok * n_used;
    const bool has_r35_k512 = (K >= 512 && (K % 512) == 0 && (
        (as->type == GGML_TYPE_Q4_K   && bctx->k_mul_mat_id_q4_k_k512_rdna35_w64 != NULL) ||
        (as->type == GGML_TYPE_Q5_K   && bctx->k_mul_mat_id_q5_k_k512_rdna35_w64 != NULL) ||
        (as->type == GGML_TYPE_Q6_K   && bctx->k_mul_mat_id_q6_k_k512_rdna35_w64 != NULL) ||
        (as->type == GGML_TYPE_IQ4_XS && bctx->k_mul_mat_id_iq4_xs_k512_rdna35_w64 != NULL)
    ));
    if (((!has_r35_k512 && n_tok >= 8) || (n_tok >= 4 && total_pairs * 2 >= n_mats)) &&
        n_mats >= 1 && n_mats <= 512 && n_used <= 64 && total_pairs <= 524288) {
        return NULL;
    }
    if (as->type == GGML_TYPE_Q4_K && K >= 512 && K < 2048 && (K % 512) == 0 &&
        bctx->k_mul_mat_id_q4_k_k512_rdna35_w64 != NULL &&
        (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX) {
        return bctx->k_mul_mat_id_q4_k_k512_rdna35_w64;
    }
    if (as->type == GGML_TYPE_Q5_K && K >= 512 && (K % 512) == 0 &&
        (n_tok == 1 || (K != 512 && K < 2048) || bctx->k_mul_mat_id_q5_k_k512_grp8_rdna35_w64 == NULL) &&
        bctx->k_mul_mat_id_q5_k_k512_rdna35_w64 != NULL &&
        (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX) {
        return bctx->k_mul_mat_id_q5_k_k512_rdna35_w64;
    }
    if (as->type == GGML_TYPE_Q6_K && K >= 512 && K < 2048 && (K % 512) == 0 &&
        bctx->k_mul_mat_id_q6_k_k512_rdna35_w64 != NULL &&
        (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX) {
        return bctx->k_mul_mat_id_q6_k_k512_rdna35_w64;
    }
    if (as->type == GGML_TYPE_IQ4_XS && K >= 512 && K < 2048 && (K % 512) == 0 && n_tok >= 2 &&
        bctx->k_mul_mat_id_iq4_xs_k512_rdna35_w64 != NULL &&
        (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX) {
        return bctx->k_mul_mat_id_iq4_xs_k512_rdna35_w64;
    }
    if (as->type == GGML_TYPE_Q6_K && K >= 1024 && (K % 256) == 0 &&
        bctx->k_mul_mat_id_q6_k_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX) {
        return bctx->k_mul_mat_id_q6_k_rdna35_w64;
    }
    if (as->type == GGML_TYPE_Q8_0 && K >= 1024 && (K % 32) == 0 &&
        bctx->k_mul_mat_id_q8_0_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX) {
        return bctx->k_mul_mat_id_q8_0_rdna35_w64;
    }
    if (as->type == GGML_TYPE_Q5_K && K >= 512 && K < 2048 && (K % 512) == 0 &&
        !(K == 512 && n_tok >= 2 && bctx->k_mul_mat_id_q5_k_k512_grp8_rdna35_w64 != NULL)) {
        return bctx->k_mul_mat_id_q5_k_f32_k512;
    }
    if (as->type == GGML_TYPE_Q6_K && K >= 512 && K < 2048 && (K % 512) == 0) {
        return bctx->k_mul_mat_id_q6_k_f32_k512;
    }
    if (as->type == GGML_TYPE_Q8_0 && K >= 32 && (K % 32) == 0 && (K < 2048 || (K % 512) != 0)) {
        return bctx->k_mul_mat_id_q8_0_f32;
    }
    if (as->type == GGML_TYPE_Q5_0 && K >= 32 && K < 2048 && (K % 32) == 0) {
        return bctx->k_mul_mat_id_q5_0_f32;
    }
    return NULL;
}

static enum ggml_status op_mul_mat_id_ex(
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
        bctx->q8_1_valid = false;
        spasm_kernel * cvt_k = (b->type == GGML_TYPE_F16) ? bctx->k_cpy_f16_f32 : bctx->k_cpy_bf16_f32;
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

    /* Expert-grouped FP16 WMMA prefill path (no quantize_q8_1 needed) */
    int64_t wmma_max_tiles = 0;
    spasm_kernel * wmma32_kern = select_mmid_wmma32_kernel(bctx, as, b, ids, dst, &wmma_max_tiles);
    if (wmma32_kern != NULL) {
        const int64_t n_mats = as->ne[2];
        const int64_t total_pairs = n_tok * n_used;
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
        if (ensure_q8_1_scratch(bctx, tiles_bytes)) {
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
                    bctx, use_wmma64 ? bctx->k_moe_group_ids_64 : bctx->k_moe_group_ids_32,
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
                .ptr_scale  = fold_wscale ? tensor_va(wscale) : 0u,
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
                spasm_kernel * w64_kern = (as->type == GGML_TYPE_NVFP4)
                    ? bctx->k_mul_mat_id_nvfp4_wmma64
                    : bctx->k_mul_mat_id_mxfp4_wmma64;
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
        spasm_kernel * f32_kern = select_mmid_f32_decode_kernel(bctx, as, b, ids, dst);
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
                f32_kern == bctx->k_mul_mat_id_q8_0_rdna35_w64 ||
                f32_kern == bctx->k_mul_mat_id_q6_k_rdna35_w64
            );
            const bool is_w64_2row = (
                f32_kern == bctx->k_mul_mat_id_q4_k_k512_rdna35_w64 ||
                f32_kern == bctx->k_mul_mat_id_q5_k_k512_rdna35_w64 ||
                f32_kern == bctx->k_mul_mat_id_q6_k_k512_rdna35_w64 ||
                f32_kern == bctx->k_mul_mat_id_iq4_xs_k512_rdna35_w64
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
    spasm_kernel * q8_1_kern = NULL;
    if (n_tok <= 65535) {
        if (as->type == GGML_TYPE_Q4_1) {
            q8_1_kern = bctx->k_mul_mat_id_q4_1_q8_1;
        } else if (as->type == GGML_TYPE_Q5_0) {
            q8_1_kern = bctx->k_mul_mat_id_q5_0_q8_1;
        } else if (as->type == GGML_TYPE_Q5_1) {
            q8_1_kern = bctx->k_mul_mat_id_q5_1_q8_1;
        } else if (as->type == GGML_TYPE_Q5_K) {
            q8_1_kern = (K >= 512 && (K % 512) == 0 && (K % 1024) != 0) ? bctx->k_mul_mat_id_q5_k_q8_1_k512 : bctx->k_mul_mat_id_q5_k_q8_1;
        } else if (as->type == GGML_TYPE_Q3_K) {
            q8_1_kern = bctx->k_mul_mat_id_q3_k_q8_1;
        } else if (as->type == GGML_TYPE_Q2_K) {
            q8_1_kern = (K >= 256 && (K % 256) == 0 && bctx->k_mul_mat_id_q2_k_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? bctx->k_mul_mat_id_q2_k_rdna35_w64
                : bctx->k_mul_mat_id_q2_k_q8_1;
        } else if (as->type == GGML_TYPE_IQ4_NL) {
            q8_1_kern = bctx->k_mul_mat_id_iq4_nl_q8_1;
        } else if (as->type == GGML_TYPE_IQ4_XS) {
            q8_1_kern = (K >= 256 && (K % 256) == 0 && bctx->k_mul_mat_id_iq4_xs_rdna35_w64 != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? bctx->k_mul_mat_id_iq4_xs_rdna35_w64
                : bctx->k_mul_mat_id_iq4_xs_q8_1;
        } else if (as->type == GGML_TYPE_MXFP4) {
            q8_1_kern = bctx->k_mul_mat_id_mxfp4_q8_1;
        } else if (as->type == GGML_TYPE_NVFP4) {
            q8_1_kern = (K >= 64 && (K % 64) == 0 && bctx->k_mul_mat_id_nvfp4_rdna35_w64 != NULL &&
                         (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                ? bctx->k_mul_mat_id_nvfp4_rdna35_w64
                : bctx->k_mul_mat_id_nvfp4_q8_1;
        } else if (as->type == GGML_TYPE_Q1_0) {
            q8_1_kern = bctx->k_mul_mat_id_q1_0_q8_1;
        } else if (as->type == GGML_TYPE_Q2_0) {
            q8_1_kern = bctx->k_mul_mat_id_q2_0_q8_1;
        } else if (as->type == GGML_TYPE_TQ1_0) {
            q8_1_kern = bctx->k_mul_mat_id_tq1_0_q8_1;
        } else if (as->type == GGML_TYPE_TQ2_0) {
            q8_1_kern = bctx->k_mul_mat_id_tq2_0_q8_1;
        } else if (as->type == GGML_TYPE_IQ2_XXS) {
            q8_1_kern = bctx->k_mul_mat_id_iq2_xxs_q8_1;
        } else if (as->type == GGML_TYPE_IQ2_XS) {
            q8_1_kern = bctx->k_mul_mat_id_iq2_xs_q8_1;
        } else if (as->type == GGML_TYPE_IQ2_S) {
            q8_1_kern = bctx->k_mul_mat_id_iq2_s_q8_1;
        } else if (as->type == GGML_TYPE_IQ3_XXS) {
            q8_1_kern = bctx->k_mul_mat_id_iq3_xxs_q8_1;
        } else if (as->type == GGML_TYPE_IQ3_S) {
            q8_1_kern = bctx->k_mul_mat_id_iq3_s_q8_1;
        } else if (as->type == GGML_TYPE_IQ1_S) {
            q8_1_kern = bctx->k_mul_mat_id_iq1_s_q8_1;
        } else if (as->type == GGML_TYPE_IQ1_M) {
            q8_1_kern = bctx->k_mul_mat_id_iq1_m_q8_1;
        } else if (as->type == GGML_TYPE_Q4_K && K >= 256 && (K % 256) == 0) {
            q8_1_kern = bctx->k_mul_mat_id_q4_k_q8_1;
        } else if (as->type == GGML_TYPE_Q6_K && K >= 256 && (K % 256) == 0) {
            q8_1_kern = (K >= 512 && (K % 512) == 0 && (K % 1024) != 0 && (M % 8) == 0) ? bctx->k_mul_mat_id_q6_k_q8_1_k512 : bctx->k_mul_mat_id_q6_k_q8_1;
        } else if (as->type == GGML_TYPE_Q4_0 && K >= 1024 && (K % 1024) == 0) {
            q8_1_kern = bctx->k_mul_mat_id_q4_0_q8_1;
        }
    }
    spasm_kernel * grp8_kern = NULL;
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
                grp8_kern = bctx->k_mul_mat_id_mxfp4_q8_1_grp8;
            } else if (as->type == GGML_TYPE_IQ4_XS) {
                grp8_kern = bctx->k_mul_mat_id_iq4_xs_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q4_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = (bctx->k_mul_mat_id_q4_k_q8_1_grp8_rdna35_w64 != NULL && K >= 1024)
                    ? bctx->k_mul_mat_id_q4_k_q8_1_grp8_rdna35_w64
                    : bctx->k_mul_mat_id_q4_k_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q6_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q6_k_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q5_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = (K == 512 && bctx->k_mul_mat_id_q5_k_k512_grp8_rdna35_w64 != NULL &&
                             (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                    ? bctx->k_mul_mat_id_q5_k_k512_grp8_rdna35_w64
                    : ((K >= 1024 && bctx->k_mul_mat_id_q5_k_q8_1_grp8_rdna35_w64 != NULL &&
                        (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                        ? bctx->k_mul_mat_id_q5_k_q8_1_grp8_rdna35_w64
                        : bctx->k_mul_mat_id_q5_k_q8_1_grp8);
            } else if (as->type == GGML_TYPE_Q2_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q2_k_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q3_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q3_k_q8_1_grp8;
            } else if (as->type == GGML_TYPE_NVFP4 && K >= 64 && (K % 64) == 0) {
                grp8_kern = bctx->k_mul_mat_id_nvfp4_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q8_0 && K >= 32 && (K % 32) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q8_0_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q5_0 && K >= 32 && (K % 32) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q5_0_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q4_0 && K >= 32 && (K % 32) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q4_0_q8_1_grp8;
            } else if (as->type == GGML_TYPE_IQ4_NL && K >= 32 && (K % 32) == 0) {
                grp8_kern = bctx->k_mul_mat_id_iq4_nl_q8_1_grp8;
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
                    bctx, bctx->k_quantize_q8_1,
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
                        bctx, bctx->k_moe_group_ids,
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
                    .pad        = {0u, 0u},
                };
                const bool is_grp8_r35_w64      = (
                    grp8_kern == bctx->k_mul_mat_id_q4_k_q8_1_grp8_rdna35_w64 ||
                    grp8_kern == bctx->k_mul_mat_id_q5_k_q8_1_grp8_rdna35_w64
                );
                const bool is_grp8_r35_w64_4row = (grp8_kern == bctx->k_mul_mat_id_q5_k_k512_grp8_rdna35_w64);
                const uint32_t g8_gx = is_grp8_r35_w64_4row
                    ? (uint32_t)(((M + 3) / 4) * 64)
                    : (is_grp8_r35_w64
                        ? ((uint32_t)M * 64u)
                        : (uint32_t)(((M + 1) / 2) * 32));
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
                (q8_1_kern == bctx->k_mul_mat_id_nvfp4_rdna35_w64) &&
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
                .ptr_bias     = (bias && q8_1_kern == bctx->k_mul_mat_id_mxfp4_q8_1) ? tensor_va(bias) : 0u,
                .bias_nb1     = (bias && q8_1_kern == bctx->k_mul_mat_id_mxfp4_q8_1) ? (uint32_t)bias->nb[1] : 0u,
                .pad_bias     = fold_wscale_q8 ? (uint32_t)wscale->nb[0] : 0u,
                .ptr_lut      = fold_wscale_q8 ? tensor_va(wscale) : iq_lut_va_for_type(bctx->dev_ctx, as->type),
            };
            const bool is_r35_w64_4row = (q8_1_kern == bctx->k_mul_mat_id_iq4_xs_rdna35_w64 ||
                                          q8_1_kern == bctx->k_mul_mat_id_q2_k_rdna35_w64 ||
                                          q8_1_kern == bctx->k_mul_mat_id_nvfp4_rdna35_w64);
            const bool is_wg128_r16 = (q8_1_kern == bctx->k_mul_mat_id_q5_k_q8_1_k512 ||
                                       q8_1_kern == bctx->k_mul_mat_id_mxfp4_q8_1);
            const bool is_wg128_r32 = (q8_1_kern == bctx->k_mul_mat_id_q6_k_q8_1_k512);
            const uint32_t gx = is_r35_w64_4row
                ? ((((uint32_t)M + 3u) / 4u) * 64u)
                : is_wg128_r16
                    ? ((((uint32_t)M + 15u) / 16u) * 128u)
                    : is_wg128_r32
                        ? ((((uint32_t)M + 31u) / 32u) * 128u)
                        : ((((uint32_t)M + 3u) / 4u) * 32u);
            const uint16_t wg_x = is_r35_w64_4row ? 64u : ((is_wg128_r16 || is_wg128_r32) ? 128u : 32u);
            return dispatch_async(
                bctx, q8_1_kern,
                gx, (uint32_t)n_used, (uint32_t)n_tok,
                wg_x, 1u, 1u,
                0u, &mka, sizeof(mka)
            );
        }
    }

    spasm_kernel * kern = NULL;
    uint32_t k_arg = (uint32_t)K;
    uint32_t rows_per_wave = 1u;
    switch (as->type) {
        case GGML_TYPE_F32:
            kern = bctx->k_mul_mat_id_f32;
            break;
        case GGML_TYPE_F16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_id_f16_vec;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_id_f16;
            }
            break;
        case GGML_TYPE_BF16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_id_bf16_vec;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_id_bf16;
            }
            break;
        case GGML_TYPE_Q8_0:
            if (K >= 512 && (K % 512) == 0) {
                kern          = bctx->k_mul_mat_id_q8_0_vec4;
                k_arg         = (uint32_t)(K / 512);
                rows_per_wave = 8u;
            } else {
                kern = bctx->k_mul_mat_id_q8_0;
            }
            break;
        case GGML_TYPE_Q4_0:
            if (K >= 512 && (K % 512) == 0) {
                kern          = bctx->k_mul_mat_id_q4_0_vec8;
                rows_per_wave = 8u;
            } else {
                kern = bctx->k_mul_mat_id_q4_0;
            }
            break;
        case GGML_TYPE_Q4_K:
            kern          = bctx->k_mul_mat_id_q4_k_vec;
            rows_per_wave = 8u;
            break;
        case GGML_TYPE_Q6_K:
            kern          = bctx->k_mul_mat_id_q6_k_vec;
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
            .ids_nb1 = (uint32_t)ids->nb[1],
            .ptr_ids = base_ids + (uint64_t)t0 * ids->nb[1],
            .pad     = {0, 0},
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

static enum ggml_status op_mul_mat_id(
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
            bctx, bctx->k_mul_mat_id_scale_f32,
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
        spasm_kernel_unload(bctx->k_quantize_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_f32);
        spasm_kernel_unload(bctx->k_mul_mat_f32_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_f32_sk);
        spasm_kernel_unload(bctx->k_mul_mat_f32_tile);
        spasm_kernel_unload(bctx->k_mul_mat_f32_small_k);
        spasm_kernel_unload(bctx->k_mul_mat_f16);
        spasm_kernel_unload(bctx->k_mul_mat_f16_vec);
        spasm_kernel_unload(bctx->k_mul_mat_f16_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_f16_vec1);
        spasm_kernel_unload(bctx->k_mul_mat_f16_k4_m1);
        spasm_kernel_unload(bctx->k_mul_mat_f16_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_f16_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_vec);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_wmma_128x64);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_wmma_64x128);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_vec8);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_q8_1_v1);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_wmma_128x64);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_wmma_64x128);
        spasm_kernel_unload(bctx->k_mul_mat_q4_1_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q4_1_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q4_1_wmma_128x64);
        spasm_kernel_unload(bctx->k_mul_mat_q4_1_wmma_64x128);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_vec);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_vec2);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_q8_1_v1);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_q8_1_mc);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_wmma_128x64);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_wmma_64x128);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_vec);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_vec2);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_q8_1_v1);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_wmma_128x64);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_wmma_64x128);
        spasm_kernel_unload(bctx->k_add_f32);
        spasm_kernel_unload(bctx->k_add_n_f32);
        spasm_kernel_unload(bctx->k_weighted_sum_f32);
        spasm_kernel_unload(bctx->k_unary_mul_f32);
        spasm_kernel_unload(bctx->k_gdn_gate_f32);
        spasm_kernel_unload(bctx->k_topk_moe_f32);
        spasm_kernel_unload(bctx->k_concat_f32);
        spasm_kernel_unload(bctx->k_concat_f32_flat);
        spasm_kernel_unload(bctx->k_cpy_f32_transpose2d);
        spasm_kernel_unload(bctx->k_cpy_f32_transpose2d_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_f32);
        spasm_kernel_unload(bctx->k_scale_f32);
        spasm_kernel_unload(bctx->k_silu_f32);
        spasm_kernel_unload(bctx->k_sigmoid_f32);
        spasm_kernel_unload(bctx->k_softplus_f32);
        spasm_kernel_unload(bctx->k_cpy_f32_f32);
        spasm_kernel_unload(bctx->k_cpy_f32_vec);
        spasm_kernel_unload(bctx->k_transpose_f32);
        spasm_kernel_unload(bctx->k_cpy_f32_f16);
        spasm_kernel_unload(bctx->k_cpy_f16_f32);
        spasm_kernel_unload(bctx->k_cpy_f32_q8_0);
        spasm_kernel_unload(bctx->k_cpy_q8_0_f32);
        spasm_kernel_unload(bctx->k_cpy_q8_0_f16);
        spasm_kernel_unload(bctx->k_cpy_q8_0_q8_0);
        spasm_kernel_unload(bctx->k_cpy_b16_b16);
        spasm_kernel_unload(bctx->k_cpy_b8_b8);
        spasm_kernel_unload(bctx->k_cpy_f32_bf16);
        spasm_kernel_unload(bctx->k_cpy_bf16_f32);
        spasm_kernel_unload(bctx->k_cpy_f16_bf16);
        spasm_kernel_unload(bctx->k_cpy_bf16_f16);
        spasm_kernel_unload(bctx->k_cpy_f32_i32);
        spasm_kernel_unload(bctx->k_cpy_f32_q4_0);
        spasm_kernel_unload(bctx->k_cpy_f32_q4_1);
        spasm_kernel_unload(bctx->k_cpy_f32_q5_0);
        spasm_kernel_unload(bctx->k_cpy_f32_q5_1);
        spasm_kernel_unload(bctx->k_cpy_q4_0_f32);
        spasm_kernel_unload(bctx->k_cpy_q4_1_f32);
        spasm_kernel_unload(bctx->k_cpy_q5_0_f32);
        spasm_kernel_unload(bctx->k_cpy_q5_1_f32);
        spasm_kernel_unload(bctx->k_rms_norm_f32);
        spasm_kernel_unload(bctx->k_rms_norm_f32_w32);
        spasm_kernel_unload(bctx->k_rms_norm_mul_f32);
        spasm_kernel_unload(bctx->k_rms_norm_mul_q8_1_rdna35_w64);
        spasm_kernel_unload(bctx->k_add_rms_norm_mul_f32);
        spasm_kernel_unload(bctx->k_add_rms_norm_mul_q8_1_rdna35_w64);
        spasm_kernel_unload(bctx->k_rms_norm_mul_add_rms_norm_mul_q8_1_rdna35_w64);
        spasm_kernel_unload(bctx->k_glu_q8_1_rdna35_w64);
        spasm_kernel_unload(bctx->k_l2_norm_f32);
        spasm_kernel_unload(bctx->k_l2_norm_clip_f32);
        spasm_kernel_unload(bctx->k_inkling_conv_f32);
        spasm_kernel_unload(bctx->k_inkling_ctrl_f32);
        spasm_kernel_unload(bctx->k_situ_f32);
        spasm_kernel_unload(bctx->k_norm_f32);
        spasm_kernel_unload(bctx->k_unary_ext);
        spasm_kernel_unload(bctx->k_glu_ext);
        spasm_kernel_unload(bctx->k_soft_max_f32);
        spasm_kernel_unload(bctx->k_soft_max_f32_wg256);
        spasm_kernel_unload(bctx->k_get_rows_f32);
        spasm_kernel_unload(bctx->k_get_rows_f32_vec);
        spasm_kernel_unload(bctx->k_get_rows_f16);
        spasm_kernel_unload(bctx->k_get_rows_q8_0);
        spasm_kernel_unload(bctx->k_get_rows_q4_0);
        spasm_kernel_unload(bctx->k_get_rows_q4_k);
        spasm_kernel_unload(bctx->k_get_rows_q6_k);
        spasm_kernel_unload(bctx->k_set_rows_f32_f16);
        spasm_kernel_unload(bctx->k_set_rows_f32_bf16);
        spasm_kernel_unload(bctx->k_set_rows_f32_f32);
        spasm_kernel_unload(bctx->k_set_rows_f32_q8_0);
        spasm_kernel_unload(bctx->k_set_rows_f32_q4_0);
        spasm_kernel_unload(bctx->k_set_rows_f32_q4_1);
        spasm_kernel_unload(bctx->k_set_rows_f32_q5_0);
        spasm_kernel_unload(bctx->k_set_rows_f32_q5_1);
        spasm_kernel_unload(bctx->k_swiglu_f32);
        spasm_kernel_unload(bctx->k_fill_f32);
        spasm_kernel_unload(bctx->k_fill_f16);
        spasm_kernel_unload(bctx->k_rope_f32);
        spasm_kernel_unload(bctx->k_mrope_f32);
        spasm_kernel_unload(bctx->k_ssm_conv_f32);
        spasm_kernel_unload(bctx->k_ssm_conv_f32_tiled);
        spasm_kernel_unload(bctx->k_gdn_128_f32);
        spasm_kernel_unload(bctx->k_gdn_128_prefill_f32);
        spasm_kernel_unload(bctx->k_gdn_gen_f32);
        spasm_kernel_unload(bctx->k_flash_attn_f16_vec);
        spasm_kernel_unload(bctx->k_flash_attn_f16_wmma_128);
        spasm_kernel_unload(bctx->k_flash_attn_f16_wmma_256);
        spasm_kernel_unload(bctx->k_flash_attn_f16_wmma_512);
        spasm_kernel_unload(bctx->k_flash_attn_f16_wmma_576);
        spasm_kernel_unload(bctx->k_flash_attn_rdna35_wmma_128);
        spasm_kernel_unload(bctx->k_flash_attn_rdna35_wmma_256);
        spasm_kernel_unload(bctx->k_flash_attn_rdna35_wmma_512);
        spasm_kernel_unload(bctx->k_fa_sparse_compact);
        spasm_kernel_unload(bctx->k_fa_top_k_to_idx);
        spasm_kernel_unload(bctx->k_flash_attn_rdna35_sparse_wmma_256);
        spasm_kernel_unload(bctx->k_flash_attn_rdna35_sparse_wmma_512);
        spasm_kernel_unload(bctx->k_flash_attn_f16_rdna35_vec);
        spasm_kernel_unload(bctx->k_flash_attn_f16_rdna35_gqa4_vec);
        spasm_kernel_unload(bctx->k_flash_attn_f16_rdna35_gqa_wmma_256);
        spasm_kernel_unload(bctx->k_flash_attn_rdna35_gqa_wmma_128);
        spasm_kernel_unload(bctx->k_flash_attn_f16_rdna35_gqa8_vec);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_rdna35_gqa8_vec);
        spasm_kernel_unload(bctx->k_flash_attn_f16_rdna35_gqa6_vec);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_rdna35_gqa6_vec);
        spasm_kernel_unload(bctx->k_flash_attn_f16_rdna35_gqa3_vec);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_rdna35_gqa3_vec);
        spasm_kernel_unload(bctx->k_flash_attn_f16_rdna35_gqa2_vec);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_q8_1_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_q8_1_mc_rdna35);
        spasm_kernel_unload(bctx->k_mul_mat_q5_k_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_q8_1_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_q8_1_smallk_rdna35_w64);
        spasm_kernel_unload(bctx->k_scale_silu_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_xs_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_q2_k_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_f16_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_f32_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_bf16_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_bf16_wmma_16x16_rdna35);
        spasm_kernel_unload(bctx->k_mul_mat_q3_k_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_nl_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_q5_0_rdna35_w64);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_vec);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_wmma_128);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_wmma_256);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_wmma_512);
        spasm_kernel_unload(bctx->k_flash_attn_gen_vec);
        spasm_kernel_unload(bctx->k_flash_attn_large_d);
        spasm_kernel_unload(bctx->k_flash_attn_split_reduce);
        spasm_kernel_unload(bctx->k_sub_f32);
        spasm_kernel_unload(bctx->k_div_f32);
        spasm_kernel_unload(bctx->k_binop_4d);
        spasm_kernel_unload(bctx->k_sqrt_f32);
        spasm_kernel_unload(bctx->k_clamp_f32);
        spasm_kernel_unload(bctx->k_repeat_f32);
        spasm_kernel_unload(bctx->k_repeat_b16);
        spasm_kernel_unload(bctx->k_sum_rows_f32);
        spasm_kernel_unload(bctx->k_add_id_f32);
        spasm_kernel_unload(bctx->k_argsort_f32);
        spasm_kernel_unload(bctx->k_argsort_bitonic_local4096);
        spasm_kernel_unload(bctx->k_argsort_bitonic_step);
        spasm_kernel_unload(bctx->k_arange_f32);
        spasm_kernel_unload(bctx->k_top_k_stage1);
        spasm_kernel_unload(bctx->k_top_k_stage2);
        spasm_kernel_unload(bctx->k_top_k_radix_f32);
        spasm_kernel_unload(bctx->k_top_k_mwg_hist);
        spasm_kernel_unload(bctx->k_top_k_mwg_scan);
        spasm_kernel_unload(bctx->k_top_k_mwg_filter);
        spasm_kernel_unload(bctx->k_top_k_mwg_finish);
        spasm_kernel_unload(bctx->k_sum_all);
        spasm_kernel_unload(bctx->k_argmax_f32);
        spasm_kernel_unload(bctx->k_count_equal_i32);
        spasm_kernel_unload(bctx->k_top_k_mask);
        spasm_kernel_unload(bctx->k_diag);
        spasm_kernel_unload(bctx->k_roll_f32);
        spasm_kernel_unload(bctx->k_out_prod);
        spasm_kernel_unload(bctx->k_ssm_scan_f32);
        spasm_kernel_unload(bctx->k_tri);
        spasm_kernel_unload(bctx->k_cumsum_f32);
        spasm_kernel_unload(bctx->k_solve_tri_f32);
        spasm_kernel_unload(bctx->k_gdn_ext_f32);
        spasm_kernel_unload(bctx->k_gdn_128_ext_f32);
        spasm_kernel_unload(bctx->k_rwkv_wkv6_f32);
        spasm_kernel_unload(bctx->k_gla_f32);
        spasm_kernel_unload(bctx->k_rwkv_wkv7_f32);
        spasm_kernel_unload(bctx->k_dsv4_hc_comb_f32);
        spasm_kernel_unload(bctx->k_dsv4_hc_pre_f32);
        spasm_kernel_unload(bctx->k_dsv4_hc_pre_q8_1_rdna35_w64);
        spasm_kernel_unload(bctx->k_dsv4_hc_post_f32);
        spasm_kernel_unload(bctx->k_lightning_indexer);
        spasm_kernel_unload(bctx->k_lightning_indexer_wmma);
        spasm_kernel_unload(bctx->k_lightning_indexer_rdna35_wmma);
        spasm_kernel_unload(bctx->k_lightning_indexer_rdna35_vec);
        spasm_kernel_unload(bctx->k_im2col);
        spasm_kernel_unload(bctx->k_im2col_1d_flat);
        spasm_kernel_unload(bctx->k_col2im_1d);
        spasm_kernel_unload(bctx->k_conv_nd);
        spasm_kernel_unload(bctx->k_conv_2d_dw);
        spasm_kernel_unload(bctx->k_conv_transpose_nd);
        spasm_kernel_unload(bctx->k_pool_nd);
        spasm_kernel_unload(bctx->k_group_norm_f32);
        spasm_kernel_unload(bctx->k_upscale_f32);
        spasm_kernel_unload(bctx->k_pad_reflect_1d_f32);
        spasm_kernel_unload(bctx->k_timestep_embedding_f32);
        spasm_kernel_unload(bctx->k_rope_ext);
        spasm_kernel_unload(bctx->k_get_rows_back);
        spasm_kernel_unload(bctx->k_repeat_back_f32);
        spasm_kernel_unload(bctx->k_silu_back);
        spasm_kernel_unload(bctx->k_rms_norm_back_f32);
        spasm_kernel_unload(bctx->k_soft_max_back_f32);
        spasm_kernel_unload(bctx->k_ce_loss_row_f32);
        spasm_kernel_unload(bctx->k_ce_loss_back_f32);
        spasm_kernel_unload(bctx->k_opt_step_adamw_f32);
        spasm_kernel_unload(bctx->k_opt_step_sgd_f32);
        spasm_kernel_unload(bctx->k_mul_mat_id_f32);
        spasm_kernel_unload(bctx->k_mul_mat_id_f16);
        spasm_kernel_unload(bctx->k_mul_mat_id_f16_vec);
        spasm_kernel_unload(bctx->k_mul_mat_id_q8_0);
        spasm_kernel_unload(bctx->k_mul_mat_id_q8_0_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_0);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_0_vec8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_k_vec);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_vec);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_q8_1);
        spasm_kernel_unload(bctx->k_get_rows_bf16);
        spasm_kernel_unload(bctx->k_get_rows_q5_k);
        spasm_kernel_unload(bctx->k_get_rows_q3_k);
        spasm_kernel_unload(bctx->k_get_rows_q2_k);
        spasm_kernel_unload(bctx->k_get_rows_iq4_xs);
        spasm_kernel_unload(bctx->k_get_rows_mxfp4);
        spasm_kernel_unload(bctx->k_mul_mat_bf16);
        spasm_kernel_unload(bctx->k_mul_mat_bf16_vec);
        spasm_kernel_unload(bctx->k_mul_mat_bf16_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_bf16_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_bf16_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q5_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q5_k_q8_1_mc);
        spasm_kernel_unload(bctx->k_mul_mat_q5_k_q8_1_v8);
        spasm_kernel_unload(bctx->k_mul_mat_q3_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q2_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_xs_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_xs_q8_1_mc);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_xs_q8_1_v8);
        spasm_kernel_unload(bctx->k_mul_mat_mxfp4_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_bf16);
        spasm_kernel_unload(bctx->k_mul_mat_id_bf16_vec);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q3_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q2_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_k_q8_1_k512);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_q8_1_k512);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_xs_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_mxfp4_q8_1);
        spasm_kernel_unload(bctx->k_tanh_f32);
        spasm_kernel_unload(bctx->k_gelu_f32);
        spasm_kernel_unload(bctx->k_log_f32);
        spasm_kernel_unload(bctx->k_cpy_i32_f32);
        spasm_kernel_unload(bctx->k_geglu_f32);
        spasm_kernel_unload(bctx->k_swiglu_oai_f32);
        spasm_kernel_unload(bctx->k_pad_f32);
        spasm_kernel_unload(bctx->k_mul_mat_id_scale_f32);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_vec_512);
        spasm_kernel_unload(bctx->k_flash_attn_gqa8_vec_64);
        spasm_kernel_unload(bctx->k_flash_attn_gqa8_vec_128);
        spasm_kernel_unload(bctx->k_flash_attn_gqa8_vec);
        spasm_kernel_unload(bctx->k_flash_attn_gqa8_vec_512);
        spasm_kernel_unload(bctx->k_flash_attn_gqa_wmma_256);
        spasm_kernel_unload(bctx->k_flash_attn_gqa_wmma_512);
        spasm_kernel_unload(bctx->k_get_rows_q4_1);
        spasm_kernel_unload(bctx->k_get_rows_q5_0);
        spasm_kernel_unload(bctx->k_get_rows_q5_1);
        spasm_kernel_unload(bctx->k_get_rows_iq4_nl);
        spasm_kernel_unload(bctx->k_get_rows_nvfp4);
        spasm_kernel_unload(bctx->k_get_rows_q1_0);
        spasm_kernel_unload(bctx->k_get_rows_q2_0);
        spasm_kernel_unload(bctx->k_get_rows_tq1_0);
        spasm_kernel_unload(bctx->k_get_rows_tq2_0);
        spasm_kernel_unload(bctx->k_get_rows_iq2_xxs);
        spasm_kernel_unload(bctx->k_get_rows_iq2_xs);
        spasm_kernel_unload(bctx->k_get_rows_iq2_s);
        spasm_kernel_unload(bctx->k_get_rows_iq3_xxs);
        spasm_kernel_unload(bctx->k_get_rows_iq3_s);
        spasm_kernel_unload(bctx->k_get_rows_iq1_s);
        spasm_kernel_unload(bctx->k_get_rows_iq1_m);
        spasm_kernel_unload(bctx->k_mul_mat_q4_1_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q5_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q5_1_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_nl_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_nvfp4_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q1_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q2_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_tq1_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_tq2_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq2_xxs_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq2_xs_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq2_s_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq3_xxs_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq3_s_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq1_s_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq1_m_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_1_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_1_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_nl_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_nvfp4_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q1_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q2_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_tq1_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_tq2_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq2_xxs_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq2_xs_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq2_s_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq3_xxs_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq3_s_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq1_s_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq1_m_q8_1);
        spasm_kernel_unload(bctx->k_moe_group_ids);
        spasm_kernel_unload(bctx->k_mul_mat_id_mxfp4_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_xs_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_k_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_k_q8_1_grp8_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_k_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_k_q8_1_grp8_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_k_k512_grp8_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_q2_k_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q3_k_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_nvfp4_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q8_0_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_0_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_0_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_nl_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_q5_0_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q5_0_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_nl_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_nl_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_mxfp4_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_mxfp4_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_nvfp4_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_nvfp4_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q5_k_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q5_k_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q2_k_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q2_k_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q3_k_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q3_k_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_xs_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_xs_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_xs_wmma_128x64);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_xs_wmma_64x128);
        spasm_kernel_unload(bctx->k_moe_group_ids_32);
        spasm_kernel_unload(bctx->k_moe_group_ids_64);
        spasm_kernel_unload(bctx->k_mul_mat_id_q8_0_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_0_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_0_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_nl_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_mxfp4_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_mxfp4_wmma64);
        spasm_kernel_unload(bctx->k_mul_mat_id_nvfp4_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_nvfp4_wmma64);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_k_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_k_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_q2_k_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_q3_k_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_xs_wmma32);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_k_f32_k512);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_f32_k512);
        spasm_kernel_unload(bctx->k_mul_mat_id_q8_0_f32);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_0_f32);
        spasm_kernel_unload(bctx->k_mul_mat_id_q8_0_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_xs_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_q2_k_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_k_k512_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_k_k512_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_k512_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_xs_k512_rdna35_w64);
        spasm_kernel_unload(bctx->k_mul_mat_id_nvfp4_rdna35_w64);
        spasm_kernel_unload(bctx->k_rms_norm_mul_rope_f32);
        spasm_kernel_unload(bctx->k_rms_norm_mul_mrope_f32);
        spasm_kernel_unload(bctx->k_rope_set_rows_f16);
        spasm_kernel_unload(bctx->k_rope_set_rows_q8_0);
        spasm_kernel_unload(bctx->k_mrope_set_rows_f16);
        spasm_kernel_unload(bctx->k_mrope_set_rows_q8_0);
        spasm_kernel_unload(bctx->k_fwht_f32);
        spasm_kernel_unload(bctx->k_fwht_set_rows_q8_0);
        if (bctx->q8_1_scratch) {
            spasm_buffer_free(bctx->q8_1_scratch);
        }
        if (bctx->q8_1_glu_scratch) {
            spasm_buffer_free(bctx->q8_1_glu_scratch);
        }
        if (bctx->src1_f32_scratch) {
            spasm_buffer_free(bctx->src1_f32_scratch);
        }
        if (bctx->dma_pending || bctx->n_deferred_gets > 0) {
            spasm_device_dma_sync(bctx->dev_ctx->dev, SPASM_SYNC_TIMEOUT_MS);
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
        if (spasm_buffer_alloc_ex(dctx->dev, SPASM_ASYNC_STAGING_BYTES, SPASM_MEM_HOST_COHERENT, &bctx->async_staging) != SPASM_OK) {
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
        spasm_status st = spasm_device_dma_sync(bctx->dev_ctx->dev, SPASM_SYNC_TIMEOUT_MS);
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

static void spasm_backend_synchronize(ggml_backend_t backend) {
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
        st = spasm_device_dma_copy_async(dctx->dev, dst_va, src_va, total, wait_ev, bctx->ev_dma_done);
    } else {
        for (size_t r = 0; r < n_copies; r++) {
            spasm_event * w = (r == 0) ? wait_ev : NULL;
            spasm_event * s = (r + 1u == n_copies) ? bctx->ev_dma_done : NULL;
            st = spasm_device_dma_copy_async(
                dctx->dev, dst_va + (uint64_t)(r * stride_tensor),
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
        st = spasm_device_dma_copy_async(dctx->dev, dst_va, src_va, total, wait_ev, bctx->ev_dma_done);
    } else {
        for (size_t r = 0; r < n_copies; r++) {
            spasm_event * w = (r == 0) ? wait_ev : NULL;
            spasm_event * s = (r + 1u == n_copies) ? bctx->ev_dma_done : NULL;
            st = spasm_device_dma_copy_async(
                dctx->dev, dst_va + (uint64_t)(r * size),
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

    if (spasm_device_dma_copy_async(dctx->dev, dst_va, src_va, nbytes, wait_ev, dst_bctx->ev_dma_done) != SPASM_OK) {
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
    struct spasm_va_range w_rngs[2];
    struct spasm_va_range r_rngs[GGML_MAX_SRC];
    int n_w = 0;
    int n_r = 0;
    for (int d = 0; d < n_dsts && d < 2; d++) {
        if (dsts[d] && tensor_va_range(dsts[d], &w_rngs[n_w])) {
            n_w++;
        }
    }
    for (int s = 0; s < n_srcs && s < GGML_MAX_SRC; s++) {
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
            s->ptr   = p;
            s->count = 1u;
            s->epoch = epoch;
            return;
        }
        if (s->ptr == p) {
            s->count++;
            return;
        }
        idx = (idx + 1u) & mask;
    }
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
    if (scale_t != NULL) {
        struct spasm_va_range r_ao, r_no, r_s;
        if (tensor_va_range(add_out, &r_ao)) {
            if ((tensor_va_range(a, &r_s) && va_overlaps(&r_ao, &r_s) && add_out->data != a->data) ||
                (tensor_va_range(b, &r_s) && va_overlaps(&r_ao, &r_s) && add_out->data != b->data) ||
                (tensor_va_range(scale_t, &r_s) && va_overlaps(&r_ao, &r_s)) ||
                (tensor_va_range(w, &r_s) && va_overlaps(&r_ao, &r_s))) {
                return false;
            }
        }
        if (tensor_va_range(mul_node, &r_no)) {
            if ((tensor_va_range(scale_t, &r_s) && va_overlaps(&r_no, &r_s)) ||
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
    if (!bctx->k_rms_norm_mul_add_rms_norm_mul_q8_1_rdna35_w64) {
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
        bctx, bctx->k_rms_norm_mul_add_rms_norm_mul_q8_1_rdna35_w64,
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
    bctx->q8_1_src_hi = base_m2 + (uint64_t)ggml_nbytes(mul2);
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
    return dispatch_async(
        bctx, bctx->k_add_n_f32,
        align_up_u32(ka.ne0, 64u), (uint32_t)dst->ne[1], 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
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
        bctx, bctx->k_weighted_sum_f32,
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
    /* RDNA 3.5 decode/speculative fast path: vectorized b128 silu/sigmoid*b + fused Q8_1
     * (eliminates 40 quantize_q8_1 dispatches + barriers on Qwen4 ssm_out & attn_out!). */
    if (bctx->k_glu_q8_1_rdna35_w64 != NULL &&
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
                bctx, bctx->k_glu_q8_1_rdna35_w64,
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
            bctx->q8_1_src_hi = base_d + (uint64_t)ggml_nbytes(dst);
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
        bctx, bctx->k_unary_mul_f32,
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
        bctx, bctx->k_gdn_gate_f32,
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
    if (!a || a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a)) {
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
    if (ggml_are_same_shape(u_op, b) && ggml_are_same_shape(b, mul_node)) {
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
    if ((mul_node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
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
        bctx, bctx->k_scale_silu_q8_1,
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
    bctx->q8_1_src_hi = base_si + (uint64_t)ggml_nbytes(silu_node);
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
    if (!bctx->k_scale_silu_q8_1 ||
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
    struct ka_topk_moe ka = {
        .ptr_logits  = tensor_va(logits),
        .ptr_bias    = bias ? tensor_va(bias) : 0u,
        .ptr_ids     = tensor_va(ids_dst),
        .ptr_weights = tensor_va(weights_dst),
        .n_exp       = n_exp,
        .n_used      = n_used,
        .logits_nb1  = (uint32_t)logits->nb[1],
        .ids_nb1     = (uint32_t)ids_dst->nb[1],
        .weights_nb1 = (uint32_t)weights_dst->nb[1],
        .flags       = flags,
        .clamp_min   = clamp_min,
        .clamp_max   = clamp_max,
    };
    return dispatch_async(
        bctx, bctx->k_topk_moe_f32,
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
    const bool ok_wmma32 = (select_mmid_wmma32_kernel(bctx, as, b, ids, mmid_node, NULL) != NULL);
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
    if (sr == NULL || sr->type != GGML_TYPE_Q8_0 ||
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
    if (!bctx->k_lightning_indexer_rdna35_vec || !gr || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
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
    if (!bctx->k_fa_top_k_to_idx ||
        !bctx->k_flash_attn_rdna35_sparse_wmma_256 ||
        !bctx->k_flash_attn_rdna35_sparse_wmma_512 ||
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
            if (max_bias != 0.0f || logit_softcap != 0.0f || n_kv_max_i32 <= 0) {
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
            const uint32_t n_kv_max = (uint32_t)n_kv_max_i32;
            const uint64_t n_blk = blocks ? (uint64_t)blocks->ne[0] : 1u;
            const uint64_t n_extra = extra ? (uint64_t)extra->ne[0] : 0u;
            const uint64_t max_emitted = (uint64_t)top_k->ne[0] * n_blk + n_extra;
            const bool k_ok = (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0);
            const bool v_ok = (v->type == GGML_TYPE_F16 || v->type == GGML_TYPE_Q8_0);
            const uint32_t sparse_tiles_per_kv = (rk2 + 15u) / 16u;
            const uint64_t sparse_y_groups_64  = (uint64_t)nq * (uint64_t)hkv * (uint64_t)sparse_tiles_per_kv;
            const uint64_t idx_bytes_64 = (((uint64_t)tkm->ne[3] * (uint64_t)nq * (uint64_t)n_kv_max * 4u) + 255u) & ~(uint64_t)255u;

            if (!k_ok || !v_ok || q->type != GGML_TYPE_F32 ||
                nq != 1u ||
                (uint32_t)tkm->ne[0] != nkv || (uint32_t)tkm->ne[1] < nq ||
                (uint32_t)keep->ne[0] != nkv ||
                nkv < 4096u || (uint64_t)nkv < 2u * (uint64_t)n_kv_max ||
                max_emitted > (uint64_t)n_kv_max ||
                rk2 != rv2 || rk2 < 1u ||
                sparse_y_groups_64 == 0u || sparse_y_groups_64 > 65535u || b > 65535u ||
                dk > 512u || dv > 512u || (dk % 16u) != 0u || (dv % 32u) != 0u ||
                (k->type == GGML_TYPE_Q8_0 && (dk % 32u) != 0u) ||
                (v->type == GGML_TYPE_Q8_0 && (dv % 32u) != 0u) ||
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
    SPASM_DEF_CLIP = 1,
    SPASM_DEF_CONV = 2,
    SPASM_DEF_CTRL = 3,
    SPASM_DEF_SITU = 4,
};

struct spasm_deferred_inkling {
    int target_idx;
    enum spasm_deferred_inkling_kind kind;
    const struct ggml_tensor * t[6];
    float f[4];
    uint32_t u0;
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
    if (!bctx->k_l2_norm_clip_f32 || !node || (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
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
    if (!bctx->k_inkling_conv_f32 || !cat || cat->op != GGML_OP_CONCAT ||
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

/* Deferred Inkling2 loop control tail fusion:
 *   TANH(f) -> MUL(., cur) -> SUB(cur, .) ... TANH(g) -> MUL(., msg) -> ADD(sub, .) */
static bool can_fuse_inkling_ctrl_def(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * tanh_f,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[4]
) {
    if (!bctx->k_inkling_ctrl_f32 || !tanh_f ||
        tanh_f->op != GGML_OP_UNARY || ggml_get_unary_op(tanh_f) != GGML_UNARY_OP_TANH ||
        (tanh_f->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        tanh_f->type != GGML_TYPE_F32 || !ggml_is_contiguous(tanh_f) ||
        ref_table_get(bctx, tanh_f) != 1u) {
        return false;
    }
    const struct ggml_tensor * f_raw = tanh_f->src[0];
    if (!f_raw || f_raw->type != GGML_TYPE_F32 || !ggml_is_contiguous(f_raw)) return false;
    const int64_t n = ggml_nelements(tanh_f);
    if (n <= 0 || n > (int64_t)UINT32_MAX || ggml_nelements(f_raw) != n) return false;

    int mul_fc_idx = find_compute_consumer(cgraph, i, n_nodes, 48, tanh_f, false);
    if (mul_fc_idx < 0 || node_done[mul_fc_idx]) return false;
    const struct ggml_tensor * mul_fc = ggml_graph_node((struct ggml_cgraph *)cgraph, mul_fc_idx);
    if (mul_fc->op != GGML_OP_MUL || (mul_fc->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        mul_fc->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_fc) ||
        ggml_nelements(mul_fc) != n || ref_table_get(bctx, mul_fc) != 1u) {
        return false;
    }
    const struct ggml_tensor * cur = (mul_fc->src[0] == tanh_f) ? mul_fc->src[1] : mul_fc->src[0];
    if (!cur || cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || ggml_nelements(cur) != n) {
        return false;
    }

    int sub_idx = find_compute_consumer(cgraph, mul_fc_idx, n_nodes, 48, mul_fc, false);
    if (sub_idx < 0 || node_done[sub_idx]) return false;
    const struct ggml_tensor * sub_c = ggml_graph_node((struct ggml_cgraph *)cgraph, sub_idx);
    if (sub_c->op != GGML_OP_SUB || (sub_c->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        sub_c->src[0] != cur || sub_c->src[1] != mul_fc ||
        sub_c->type != GGML_TYPE_F32 || !ggml_is_contiguous(sub_c) ||
        ggml_nelements(sub_c) != n || ref_table_get(bctx, sub_c) != 1u) {
        return false;
    }

    int add_idx = find_compute_consumer(cgraph, sub_idx, n_nodes, 96, sub_c, false);
    if (add_idx < 0 || node_done[add_idx]) return false;
    const struct ggml_tensor * add_n = ggml_graph_node((struct ggml_cgraph *)cgraph, add_idx);
    if (add_n->op != GGML_OP_ADD || add_n->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(add_n) || ggml_nelements(add_n) != n) {
        return false;
    }
    const struct ggml_tensor * mul_gm = (add_n->src[0] == sub_c) ? add_n->src[1] : add_n->src[0];
    if (!mul_gm || mul_gm->op != GGML_OP_MUL || (mul_gm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        mul_gm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_gm) ||
        ggml_nelements(mul_gm) != n || ref_table_get(bctx, mul_gm) != 1u) {
        return false;
    }
    int mul_gm_idx = find_node_idx_in_range(cgraph, i + 1, add_idx, mul_gm);
    if (mul_gm_idx < 0 || node_done[mul_gm_idx]) return false;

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
        tanh_g->type != GGML_TYPE_F32 || !ggml_is_contiguous(tanh_g) || ggml_nelements(tanh_g) != n ||
        msg->type != GGML_TYPE_F32 || !ggml_is_contiguous(msg) || ggml_nelements(msg) != n) {
        return false;
    }
    const struct ggml_tensor * g_raw = tanh_g->src[0];
    if (!g_raw || g_raw->type != GGML_TYPE_F32 || !ggml_is_contiguous(g_raw) || ggml_nelements(g_raw) != n) {
        return false;
    }
    int tanh_g_idx = find_node_idx_in_range(cgraph, i + 1, mul_gm_idx, tanh_g);
    if (tanh_g_idx < 0 || node_done[tanh_g_idx]) return false;

    int cur_i = find_node_idx_in_range(cgraph, i + 1, mul_fc_idx, cur);
    int msg_i = find_node_idx_in_range(cgraph, i + 1, mul_gm_idx, msg);
    int g_i   = find_node_idx_in_range(cgraph, i + 1, tanh_g_idx, g_raw);
    int skip4[4] = { mul_fc_idx, sub_idx, tanh_g_idx, mul_gm_idx };
    const struct ggml_tensor * ins[4] = { cur, msg, f_raw, g_raw };
    int in_rdy[4] = { cur_i >= 0 ? cur_i : i, msg_i >= 0 ? msg_i : i, i, g_i >= 0 ? g_i : i };
    const struct ggml_tensor * forb[5] = { tanh_f, mul_fc, sub_c, tanh_g, mul_gm };
    if (!deferred_range_safe(cgraph, i, add_idx, skip4, 4, ins, in_rdy, 4, forb, 5, NULL, -1)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = add_idx;
    out_def->kind       = SPASM_DEF_CTRL;
    out_def->t[0]       = cur;
    out_def->t[1]       = msg;
    out_def->t[2]       = f_raw;
    out_def->t[3]       = g_raw;
    for (int k = 0; k < 4; k++) out_skip_idxs[k] = skip4[k];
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
    if (!bctx->k_situ_f32 || !sc_g1 || sc_g1->op != GGML_OP_SCALE ||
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

static enum ggml_status spasm_backend_graph_compute(
    ggml_backend_t backend,
    struct ggml_cgraph * cgraph
) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    const int pmode = spasm_profile_mode();
    const bool prof = (pmode == 1);
    const bool prof_fast = (pmode == 2);
    double t_graph_start = prof_fast ? now_us() : 0.0;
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

    struct spasm_hazard_state haz;
    haz.n_writes = 0;
    haz.n_reads  = 0;
    bctx->next_no_barrier = false;
    bctx->q8_1_valid      = false;
    bctx->q8_1_glu_valid  = false;
    bctx->moe_tiles_valid = false;
    bctx->batch_doorbell  = !prof;

    ref_table_reset(bctx, n_nodes);
    for (int i = 0; i < n_nodes; i++) {
        struct ggml_tensor * t = ggml_graph_node(cgraph, i);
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

    struct spasm_deferred_inkling deferred_ink[1024];
    int n_deferred_ink = 0;
    int16_t deferred_ink_map_stack[16384];
    int16_t * deferred_ink_map = (n_nodes <= (int)(sizeof(deferred_ink_map_stack) / sizeof(deferred_ink_map_stack[0])))
        ? deferred_ink_map_stack
        : (int16_t *)malloc((size_t)(n_nodes > 0 ? n_nodes : 1) * sizeof(int16_t));
    if (deferred_ink_map && n_nodes > 0) {
        memset(deferred_ink_map, -1, (size_t)n_nodes * sizeof(int16_t));
    }

    for (int i = 0; i < n_nodes; i++) {
        if (node_done && node_done[i]) {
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
        if (node_done && n_deferred_ink < 1024) {
            struct spasm_deferred_inkling def_e;
            int sk[20], n_sk = 0;
            bool matched_def = false;
            if (node->op == GGML_OP_MUL || node->op == GGML_OP_L2_NORM) {
                matched_def = can_fuse_l2_norm_clip_def(bctx, cgraph, i, n_nodes, node_done, node, &def_e, sk, &n_sk);
            } else if (node->op == GGML_OP_CONCAT) {
                matched_def = can_fuse_inkling_conv_def(bctx, cgraph, i, n_nodes, node_done, node, &def_e, sk, &n_sk);
            } else if (node->op == GGML_OP_UNARY) {
                if (can_fuse_inkling_ctrl_def(bctx, cgraph, i, n_nodes, node_done, node, &def_e, sk)) {
                    n_sk = 4;
                    matched_def = true;
                }
            } else if (node->op == GGML_OP_SCALE) {
                matched_def = can_fuse_situ_def(bctx, cgraph, i, n_nodes, node_done, node, &def_e, sk, &n_sk);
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
        const bool fuse_unary_mul = (node->op == GGML_OP_UNARY) &&
            can_fuse_unary_mul(bctx, cgraph, i, n_nodes, node, &fused_a, &fused_b, &fused_c, &fused_next, &fused_mode, &fused_last_idx);
        const bool fuse_unary_hc_post = (!fuse_unary_mul) && (node->op == GGML_OP_UNARY) &&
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

        if (!prof) {
            if (fuse_add_rms) {
                const struct ggml_tensor * fdsts[2] = { fused_add_out, fused_next };
                const struct ggml_tensor * fsrcs[4] = { node->src[0], node->src[1], fused_w, fused_c };
                bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, fused_c ? 4 : 3);
            } else if (fuse_gdn_gate) {
                const struct ggml_tensor * fsrcs[3] = { fused_a, fused_b, fused_c };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 3);
            } else if (fuse_topk_presm || fuse_topk_postsm) {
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
                } else if (d->kind == SPASM_DEF_CTRL) {
                    const struct ggml_tensor * fsrcs[4] = { d->t[0], d->t[1], d->t[2], d->t[3] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 4);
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
                if ((fuse_topk_presm || fuse_topk_postsm) && tensor_va_range(fused_ids, &d_rng) && va_overlaps(&d_rng, &q_rng)) {
                    bctx->q8_1_valid = false;
                }
                if (di_idx >= 0 && deferred_ink[di_idx].kind == SPASM_DEF_CONV &&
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
                if ((fuse_topk_presm || fuse_topk_postsm) && tensor_va_range(fused_ids, &d_rng) && va_overlaps(&d_rng, &g_rng)) {
                    bctx->q8_1_glu_valid = false;
                }
                if (di_idx >= 0 && deferred_ink[di_idx].kind == SPASM_DEF_CONV &&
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
                if ((fuse_topk_presm || fuse_topk_postsm) && tensor_va_range(fused_ids, &d_rng) && va_overlaps(&d_rng, &m_rng)) {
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
            } else if (d->kind == SPASM_DEF_CTRL) {
                st = op_inkling_ctrl_f32(bctx, d->t[0], d->t[1], d->t[2], d->t[3], node);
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
                    st = op_binary_f32(bctx, node, bctx->k_add_f32);
                }
                break;

            case GGML_OP_ADD_ID:
                st = op_add_id_f32(bctx, node);
                break;

            case GGML_OP_SUB:
                st = op_binary_f32(bctx, node, bctx->k_sub_f32);
                break;

            case GGML_OP_MUL:
                if (fuse_mul_add_n) {
                    st = op_weighted_sum(bctx, fused_a, fused_b, fused_next);
                    i = fused_last_idx;
                } else {
                    st = op_binary_f32(bctx, node, bctx->k_mul_f32);
                }
                break;

            case GGML_OP_DIV:
                st = op_binary_f32(bctx, node, bctx->k_div_f32);
                break;

            case GGML_OP_SQRT:
                st = op_unary_f32(bctx, node, bctx->k_sqrt_f32);
                break;

            case GGML_OP_LOG:
                st = op_unary_f32(bctx, node, bctx->k_log_f32);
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
                if (fuse_unary_mul) {
                    st = op_unary_mul(bctx, fused_a, fused_b, fused_c, fused_next, fused_mode);
                    i = fused_last_idx;
                } else if (fuse_unary_hc_post) {
                    st = op_dsv4_hc_post_f32_ex(bctx, fused_next, fused_a, fused_scale, true);
                    i = fused_last_idx;
                } else {
                    enum ggml_unary_op uop = ggml_get_unary_op(node);
                    const bool all_f32 = (node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32);
                    if (all_f32 && uop == GGML_UNARY_OP_SILU) {
                        st = op_unary_f32(bctx, node, bctx->k_silu_f32);
                    } else if (all_f32 && uop == GGML_UNARY_OP_SIGMOID) {
                        st = op_unary_f32(bctx, node, bctx->k_sigmoid_f32);
                    } else if (all_f32 && uop == GGML_UNARY_OP_SOFTPLUS) {
                        st = op_unary_f32(bctx, node, bctx->k_softplus_f32);
                    } else if (all_f32 && uop == GGML_UNARY_OP_TANH) {
                        st = op_unary_f32(bctx, node, bctx->k_tanh_f32);
                    } else if (all_f32 && uop == GGML_UNARY_OP_GELU) {
                        st = op_unary_f32(bctx, node, bctx->k_gelu_f32);
                    } else {
                        int ext_id = unary_op_to_ext_id(uop);
                        if (ext_id < 0) {
                            fprintf(stderr, "ggml-spasm: unsupported unary op %s\n", ggml_op_desc(node));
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
                    st = op_norm_f32_ex(bctx, node, fused_next, bctx->k_rms_norm_f32, fused_scale);
                    i = fused_last_idx;
                } else {
                    st = op_norm_f32(bctx, node, bctx->k_rms_norm_f32);
                }
                break;

            case GGML_OP_L2_NORM:
                st = op_norm_f32(bctx, node, bctx->k_l2_norm_f32);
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
                    bctx->k_glu_q8_1_rdna35_w64 != NULL &&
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
                    st = op_glu_2d(bctx, node, bctx->k_geglu_f32, 0.0f, 0.0f);
                } else if (all_f32 && gop == GGML_GLU_OP_SWIGLU_OAI) {
                    float alpha = 1.702f;
                    float limit = 7.0f;
                    memcpy(&alpha, (const float *)node->op_params + 2, sizeof(float));
                    memcpy(&limit, (const float *)node->op_params + 3, sizeof(float));
                    st = op_glu_2d(bctx, node, bctx->k_swiglu_oai_f32, -alpha * 1.44269504088896340736f, limit);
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
                st = op_flash_attn_ext_ex(bctx, node, fused_fa_tkm);
                break;

            default:
                fprintf(stderr, "ggml-spasm: unsupported op %s\n", ggml_op_desc(node));
                if (node_done && node_done != node_done_stack) free(node_done);
                return GGML_STATUS_FAILED;
        }

        bctx->next_no_barrier = false;

        if (st != GGML_STATUS_SUCCESS) {
            if (node_done && node_done != node_done_stack) free(node_done);
            return st;
        }
        if (prof && node->op < GGML_OP_COUNT) {
            uint32_t dd = bctx->pending_dispatches - d0;
            spasm_backend_synchronize(backend);
            double dt = now_us() - t0;
            op_us[node->op] += dt;
            op_cnt[node->op] += 1;
            op_disp[node->op] += dd;
            if (dt > 5000.0) {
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

    bctx->batch_doorbell = false;
    spasm_queue_flush(bctx->queue);

    if (prof_fast) {
        static double prev_end = 0.0;
        double t_submit = now_us() - t_graph_start;
        uint32_t n_disp = bctx->pending_dispatches - d_graph_start;
        uint32_t n_conc = bctx->concurrent_dispatches - c_graph_start;
        spasm_backend_synchronize(backend);
        double now = now_us();
        double t_total = now - t_graph_start;
        double gap = prev_end > 0.0 ? (t_graph_start - prev_end) : 0.0;
        prev_end = now;
        fprintf(stderr, "SPASM_FAST graph nodes=%d dispatches=%u concurrent=%u submit=%.1f us gpu_total=%.1f us gap=%.1f us\n",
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

static void spasm_backend_graph_optimize(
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
    if (spasm_ctx_device_available_vram_bytes(dctx->ctx, dctx->spasm_dev_idx, &avail) != SPASM_OK) {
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

    spasm_status st = spasm_queue_create(dctx->dev, &bctx->queue);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: queue_create failed (%d): %s\n",
                (int)st, spasm_last_error());
        free(bctx);
        return NULL;
    }

#define load_embedded_kernel(c, d, s, l, lbl) load_embedded_kernel_arch((c), (d), dctx->arch, (s), (l), (lbl))
#define load_wmma_mm_kernel(c, d, s, l, lbl)  (bctx->has_wmma_mm ? load_embedded_kernel_arch((c), (d), dctx->arch, (s), (l), (lbl)) : NULL)
#define load_wmma_r4_kernel(c, d, s, l, lbl)  (bctx->has_wmma_rdna4 ? load_embedded_kernel_arch((c), (d), dctx->arch, (s), (l), (lbl)) : NULL)

    bctx->k_quantize_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_QUANTIZE_Q8_1,    SPASM_KLEN_QUANTIZE_Q8_1,    "quantize_q8_1");
    bctx->k_mul_mat_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F32,      SPASM_KLEN_MUL_MAT_F32,      "mul_mat_f32");
    bctx->k_mul_mat_f32_vec4 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F32_VEC4, SPASM_KLEN_MUL_MAT_F32_VEC4, "mul_mat_f32_vec4");
    bctx->k_mul_mat_f32_sk   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F32_SK,   SPASM_KLEN_MUL_MAT_F32_SK,   "mul_mat_f32_sk");
    bctx->k_mul_mat_f32_tile = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F32_TILE, SPASM_KLEN_MUL_MAT_F32_TILE, "mul_mat_f32_tile");
    bctx->k_mul_mat_f32_small_k = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F32_SMALL_K, SPASM_KLEN_MUL_MAT_F32_SMALL_K, "mul_mat_f32_small_k");
    bctx->k_mul_mat_f16      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16,      SPASM_KLEN_MUL_MAT_F16,      "mul_mat_f16");
    bctx->k_mul_mat_f16_vec  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16_VEC,  SPASM_KLEN_MUL_MAT_F16_VEC,  "mul_mat_f16_vec");
    bctx->k_mul_mat_f16_vec4 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16_VEC4, SPASM_KLEN_MUL_MAT_F16_VEC4, "mul_mat_f16_vec4");
    bctx->k_mul_mat_f16_vec1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16_VEC1,  SPASM_KLEN_MUL_MAT_F16_VEC1,  "mul_mat_f16_vec1");
    bctx->k_mul_mat_f16_k4_m1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16_K4_M1, SPASM_KLEN_MUL_MAT_F16_K4_M1, "mul_mat_f16_k4_m1");
    bctx->k_mul_mat_f16_wmma = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16_WMMA, SPASM_KLEN_MUL_MAT_F16_WMMA, "mul_mat_f16_wmma");
    bctx->k_mul_mat_f16_wmma_lg = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16_WMMA_LG, SPASM_KLEN_MUL_MAT_F16_WMMA_LG, "mul_mat_f16_wmma_lg");
    bctx->k_mul_mat_q8_0      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0,      SPASM_KLEN_MUL_MAT_Q8_0,      "mul_mat_q8_0");
    bctx->k_mul_mat_q8_0_vec  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_VEC,  SPASM_KLEN_MUL_MAT_Q8_0_VEC,  "mul_mat_q8_0_vec");
    bctx->k_mul_mat_q8_0_vec4    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_VEC4,    SPASM_KLEN_MUL_MAT_Q8_0_VEC4,    "mul_mat_q8_0_vec4");
    bctx->k_mul_mat_q8_0_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_Q8_1,    SPASM_KLEN_MUL_MAT_Q8_0_Q8_1,    "mul_mat_q8_0_q8_1");
    bctx->k_mul_mat_q8_0_wmma    = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_WMMA,    SPASM_KLEN_MUL_MAT_Q8_0_WMMA,    "mul_mat_q8_0_wmma");
    bctx->k_mul_mat_q8_0_wmma_lg = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_WMMA_LG, SPASM_KLEN_MUL_MAT_Q8_0_WMMA_LG, "mul_mat_q8_0_wmma_lg");
    bctx->k_mul_mat_q8_0_wmma_128x64 = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_WMMA_128X64, SPASM_KLEN_MUL_MAT_Q8_0_WMMA_128X64, "mul_mat_q8_0_wmma_128x64");
    bctx->k_mul_mat_q8_0_wmma_64x128 = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_WMMA_64X128, SPASM_KLEN_MUL_MAT_Q8_0_WMMA_64X128, "mul_mat_q8_0_wmma_64x128");
    bctx->k_mul_mat_q4_0         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0,         SPASM_KLEN_MUL_MAT_Q4_0,         "mul_mat_q4_0");
    bctx->k_mul_mat_q4_0_vec4    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_VEC4,    SPASM_KLEN_MUL_MAT_Q4_0_VEC4,    "mul_mat_q4_0_vec4");
    bctx->k_mul_mat_q4_0_vec8    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_VEC8,    SPASM_KLEN_MUL_MAT_Q4_0_VEC8,    "mul_mat_q4_0_vec8");
    bctx->k_mul_mat_q4_0_q8_1_v1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_Q8_1_V1, SPASM_KLEN_MUL_MAT_Q4_0_Q8_1_V1, "mul_mat_q4_0_q8_1_v1");
    bctx->k_mul_mat_q4_0_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_Q8_1,    SPASM_KLEN_MUL_MAT_Q4_0_Q8_1,    "mul_mat_q4_0_q8_1");
    bctx->k_mul_mat_q4_0_wmma    = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_WMMA,    SPASM_KLEN_MUL_MAT_Q4_0_WMMA,    "mul_mat_q4_0_wmma");
    bctx->k_mul_mat_q4_0_wmma_lg = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_WMMA_LG, SPASM_KLEN_MUL_MAT_Q4_0_WMMA_LG, "mul_mat_q4_0_wmma_lg");
    bctx->k_mul_mat_q4_0_wmma_128x64 = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_WMMA_128X64, SPASM_KLEN_MUL_MAT_Q4_0_WMMA_128X64, "mul_mat_q4_0_wmma_128x64");
    bctx->k_mul_mat_q4_0_wmma_64x128 = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_WMMA_64X128, SPASM_KLEN_MUL_MAT_Q4_0_WMMA_64X128, "mul_mat_q4_0_wmma_64x128");
    bctx->k_mul_mat_q4_1_wmma    = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_1_WMMA,    SPASM_KLEN_MUL_MAT_Q4_1_WMMA,    "mul_mat_q4_1_wmma");
    bctx->k_mul_mat_q4_1_wmma_lg = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_1_WMMA_LG, SPASM_KLEN_MUL_MAT_Q4_1_WMMA_LG, "mul_mat_q4_1_wmma_lg");
    bctx->k_mul_mat_q4_1_wmma_128x64 = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_1_WMMA_128X64, SPASM_KLEN_MUL_MAT_Q4_1_WMMA_128X64, "mul_mat_q4_1_wmma_128x64");
    bctx->k_mul_mat_q4_1_wmma_64x128 = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_1_WMMA_64X128, SPASM_KLEN_MUL_MAT_Q4_1_WMMA_64X128, "mul_mat_q4_1_wmma_64x128");
    bctx->k_mul_mat_q4_k_vec     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_VEC,     SPASM_KLEN_MUL_MAT_Q4_K_VEC,     "mul_mat_q4_k_vec");
    bctx->k_mul_mat_q4_k_vec2    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_VEC2,    SPASM_KLEN_MUL_MAT_Q4_K_VEC2,    "mul_mat_q4_k_vec2");
    bctx->k_mul_mat_q4_k_q8_1_v1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_Q8_1_V1, SPASM_KLEN_MUL_MAT_Q4_K_Q8_1_V1, "mul_mat_q4_k_q8_1_v1");
    bctx->k_mul_mat_q4_k_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_Q8_1,    SPASM_KLEN_MUL_MAT_Q4_K_Q8_1,    "mul_mat_q4_k_q8_1");
    bctx->k_mul_mat_q4_k_q8_1_mc = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_Q8_1_MC, SPASM_KLEN_MUL_MAT_Q4_K_Q8_1_MC, "mul_mat_q4_k_q8_1_mc");
    bctx->k_mul_mat_q4_k_wmma    = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_WMMA,    SPASM_KLEN_MUL_MAT_Q4_K_WMMA,    "mul_mat_q4_k_wmma");
    bctx->k_mul_mat_q4_k_wmma_lg = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_WMMA_LG, SPASM_KLEN_MUL_MAT_Q4_K_WMMA_LG, "mul_mat_q4_k_wmma_lg");
    bctx->k_mul_mat_q4_k_wmma_128x64 = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_WMMA_128X64, SPASM_KLEN_MUL_MAT_Q4_K_WMMA_128X64, "mul_mat_q4_k_wmma_128x64");
    bctx->k_mul_mat_q4_k_wmma_64x128 = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_WMMA_64X128, SPASM_KLEN_MUL_MAT_Q4_K_WMMA_64X128, "mul_mat_q4_k_wmma_64x128");
    bctx->k_mul_mat_q6_k_vec     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_VEC,     SPASM_KLEN_MUL_MAT_Q6_K_VEC,     "mul_mat_q6_k_vec");
    bctx->k_mul_mat_q6_k_vec2    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_VEC2,    SPASM_KLEN_MUL_MAT_Q6_K_VEC2,    "mul_mat_q6_k_vec2");
    bctx->k_mul_mat_q6_k_q8_1_v1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_Q8_1_V1, SPASM_KLEN_MUL_MAT_Q6_K_Q8_1_V1, "mul_mat_q6_k_q8_1_v1");
    bctx->k_mul_mat_q6_k_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_Q8_1,    SPASM_KLEN_MUL_MAT_Q6_K_Q8_1,    "mul_mat_q6_k_q8_1");
    bctx->k_mul_mat_q6_k_wmma    = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_WMMA,    SPASM_KLEN_MUL_MAT_Q6_K_WMMA,    "mul_mat_q6_k_wmma");
    bctx->k_mul_mat_q6_k_wmma_lg = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_WMMA_LG, SPASM_KLEN_MUL_MAT_Q6_K_WMMA_LG, "mul_mat_q6_k_wmma_lg");
    bctx->k_mul_mat_q6_k_wmma_128x64 = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_WMMA_128X64, SPASM_KLEN_MUL_MAT_Q6_K_WMMA_128X64, "mul_mat_q6_k_wmma_128x64");
    bctx->k_mul_mat_q6_k_wmma_64x128 = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_WMMA_64X128, SPASM_KLEN_MUL_MAT_Q6_K_WMMA_64X128, "mul_mat_q6_k_wmma_64x128");
    bctx->k_add_f32          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ADD_F32,          SPASM_KLEN_ADD_F32,          "add_f32");
    bctx->k_add_n_f32        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ADD_N_F32,        SPASM_KLEN_ADD_N_F32,        "add_n_f32");
    bctx->k_weighted_sum_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_WEIGHTED_SUM_F32, SPASM_KLEN_WEIGHTED_SUM_F32, "weighted_sum_f32");
    bctx->k_unary_mul_f32    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_UNARY_MUL_F32,    SPASM_KLEN_UNARY_MUL_F32,    "unary_mul_f32");
    bctx->k_gdn_gate_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GDN_GATE_F32,     SPASM_KLEN_GDN_GATE_F32,     "gdn_gate_f32");
    bctx->k_topk_moe_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TOPK_MOE_F32,     SPASM_KLEN_TOPK_MOE_F32,     "topk_moe_f32");
    bctx->k_concat_f32          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CONCAT_F32,          SPASM_KLEN_CONCAT_F32,          "concat_f32");
    bctx->k_concat_f32_flat     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CONCAT_F32_FLAT,     SPASM_KLEN_CONCAT_F32_FLAT,     "concat_f32_flat");
    bctx->k_cpy_f32_transpose2d = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_TRANSPOSE2D, SPASM_KLEN_CPY_F32_TRANSPOSE2D, "cpy_f32_transpose2d");
    bctx->k_cpy_f32_transpose2d_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_TRANSPOSE2D_RDNA35_W64, SPASM_KLEN_CPY_F32_TRANSPOSE2D_RDNA35_W64, "cpy_f32_transpose2d_rdna35_w64")
        : NULL;
    bctx->k_mul_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_F32,      SPASM_KLEN_MUL_F32,      "mul_f32");
    bctx->k_scale_f32    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SCALE_F32,    SPASM_KLEN_SCALE_F32,    "scale_f32");
    bctx->k_silu_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SILU_F32,     SPASM_KLEN_SILU_F32,     "silu_f32");
    bctx->k_sigmoid_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SIGMOID_F32,  SPASM_KLEN_SIGMOID_F32,  "sigmoid_f32");
    bctx->k_softplus_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SOFTPLUS_F32, SPASM_KLEN_SOFTPLUS_F32, "softplus_f32");
    bctx->k_cpy_f32_f32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_F32,   SPASM_KLEN_CPY_F32_F32,   "cpy_f32_f32");
    bctx->k_cpy_f32_vec   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_VEC,   SPASM_KLEN_CPY_F32_VEC,   "cpy_f32_vec");
    bctx->k_transpose_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TRANSPOSE_F32, SPASM_KLEN_TRANSPOSE_F32, "transpose_f32");
    bctx->k_cpy_f32_f16   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_F16,   SPASM_KLEN_CPY_F32_F16,   "cpy_f32_f16");
    bctx->k_cpy_f16_f32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F16_F32,   SPASM_KLEN_CPY_F16_F32,   "cpy_f16_f32");
    bctx->k_cpy_f32_q8_0  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_Q8_0,  SPASM_KLEN_CPY_F32_Q8_0,  "cpy_f32_q8_0");
    bctx->k_cpy_q8_0_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_Q8_0_F32,  SPASM_KLEN_CPY_Q8_0_F32,  "cpy_q8_0_f32");
    bctx->k_cpy_q8_0_f16  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_Q8_0_F16,  SPASM_KLEN_CPY_Q8_0_F16,  "cpy_q8_0_f16");
    bctx->k_cpy_q8_0_q8_0 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_Q8_0_Q8_0, SPASM_KLEN_CPY_Q8_0_Q8_0, "cpy_q8_0_q8_0");
    bctx->k_cpy_b16_b16   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_B16_B16,   SPASM_KLEN_CPY_B16_B16,   "cpy_b16_b16");
    bctx->k_cpy_b8_b8     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_B8_B8,     SPASM_KLEN_CPY_B8_B8,     "cpy_b8_b8");
    bctx->k_cpy_f32_bf16  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_BF16,  SPASM_KLEN_CPY_F32_BF16,  "cpy_f32_bf16");
    bctx->k_cpy_bf16_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_BF16_F32,  SPASM_KLEN_CPY_BF16_F32,  "cpy_bf16_f32");
    bctx->k_cpy_f16_bf16  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F16_BF16,  SPASM_KLEN_CPY_F16_BF16,  "cpy_f16_bf16");
    bctx->k_cpy_bf16_f16  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_BF16_F16,  SPASM_KLEN_CPY_BF16_F16,  "cpy_bf16_f16");
    bctx->k_cpy_f32_i32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_I32,   SPASM_KLEN_CPY_F32_I32,   "cpy_f32_i32");
    bctx->k_cpy_f32_q4_0  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_Q4_0,  SPASM_KLEN_CPY_F32_Q4_0,  "cpy_f32_q4_0");
    bctx->k_cpy_f32_q4_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_Q4_1,  SPASM_KLEN_CPY_F32_Q4_1,  "cpy_f32_q4_1");
    bctx->k_cpy_f32_q5_0  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_Q5_0,  SPASM_KLEN_CPY_F32_Q5_0,  "cpy_f32_q5_0");
    bctx->k_cpy_f32_q5_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_Q5_1,  SPASM_KLEN_CPY_F32_Q5_1,  "cpy_f32_q5_1");
    bctx->k_cpy_q4_0_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_Q4_0_F32,  SPASM_KLEN_CPY_Q4_0_F32,  "cpy_q4_0_f32");
    bctx->k_cpy_q4_1_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_Q4_1_F32,  SPASM_KLEN_CPY_Q4_1_F32,  "cpy_q4_1_f32");
    bctx->k_cpy_q5_0_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_Q5_0_F32,  SPASM_KLEN_CPY_Q5_0_F32,  "cpy_q5_0_f32");
    bctx->k_cpy_q5_1_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_Q5_1_F32,  SPASM_KLEN_CPY_Q5_1_F32,  "cpy_q5_1_f32");
    bctx->k_rms_norm_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_F32,         SPASM_KLEN_RMS_NORM_F32,         "rms_norm_f32");
    bctx->k_rms_norm_f32_w32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_F32_W32,     SPASM_KLEN_RMS_NORM_F32_W32,     "rms_norm_f32_w32");
    bctx->k_rms_norm_mul_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_MUL_F32,     SPASM_KLEN_RMS_NORM_MUL_F32,     "rms_norm_mul_f32");
    bctx->k_rms_norm_mul_q8_1_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_MUL_Q8_1_RDNA35_W64, SPASM_KLEN_RMS_NORM_MUL_Q8_1_RDNA35_W64, "rms_norm_mul_q8_1_rdna35_w64")
        : NULL;
    bctx->k_add_rms_norm_mul_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ADD_RMS_NORM_MUL_F32, SPASM_KLEN_ADD_RMS_NORM_MUL_F32, "add_rms_norm_mul_f32");
    bctx->k_add_rms_norm_mul_q8_1_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ADD_RMS_NORM_MUL_Q8_1_RDNA35_W64, SPASM_KLEN_ADD_RMS_NORM_MUL_Q8_1_RDNA35_W64, "add_rms_norm_mul_q8_1_rdna35_w64")
        : NULL;
    bctx->k_rms_norm_mul_add_rms_norm_mul_q8_1_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_MUL_ADD_RMS_NORM_MUL_Q8_1_RDNA35_W64, SPASM_KLEN_RMS_NORM_MUL_ADD_RMS_NORM_MUL_Q8_1_RDNA35_W64, "rms_norm_mul_add_rms_norm_mul_q8_1_rdna35_w64")
        : NULL;
    bctx->k_glu_q8_1_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GLU_Q8_1_RDNA35_W64, SPASM_KLEN_GLU_Q8_1_RDNA35_W64, "glu_q8_1_rdna35_w64")
        : NULL;
    bctx->k_l2_norm_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_L2_NORM_F32,      SPASM_KLEN_L2_NORM_F32,      "l2_norm_f32");
    bctx->k_l2_norm_clip_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_L2_NORM_CLIP_F32, SPASM_KLEN_L2_NORM_CLIP_F32, "l2_norm_clip_f32");
    bctx->k_inkling_conv_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_INKLING_CONV_F32, SPASM_KLEN_INKLING_CONV_F32, "inkling_conv_f32");
    bctx->k_inkling_ctrl_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_INKLING_CTRL_F32, SPASM_KLEN_INKLING_CTRL_F32, "inkling_ctrl_f32");
    bctx->k_situ_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SITU_F32,         SPASM_KLEN_SITU_F32,         "situ_f32");
    bctx->k_norm_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_NORM_F32,         SPASM_KLEN_NORM_F32,         "norm_f32");
    bctx->k_unary_ext        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_UNARY_EXT,        SPASM_KLEN_UNARY_EXT,        "unary_ext");
    bctx->k_glu_ext          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GLU_EXT,          SPASM_KLEN_GLU_EXT,          "glu_ext");
    bctx->k_soft_max_f32       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SOFT_MAX_F32,       SPASM_KLEN_SOFT_MAX_F32,       "soft_max_f32");
    bctx->k_soft_max_f32_wg256 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SOFT_MAX_F32_WG256, SPASM_KLEN_SOFT_MAX_F32_WG256, "soft_max_f32_wg256");
    bctx->k_get_rows_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_F32,     SPASM_KLEN_GET_ROWS_F32,     "get_rows_f32");
    bctx->k_get_rows_f32_vec = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_F32_VEC, SPASM_KLEN_GET_ROWS_F32_VEC, "get_rows_f32_vec");
    bctx->k_get_rows_f16     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_F16,     SPASM_KLEN_GET_ROWS_F16,     "get_rows_f16");
    bctx->k_get_rows_q8_0    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q8_0,    SPASM_KLEN_GET_ROWS_Q8_0,    "get_rows_q8_0");
    bctx->k_get_rows_q4_0    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q4_0,    SPASM_KLEN_GET_ROWS_Q4_0,    "get_rows_q4_0");
    bctx->k_get_rows_q4_k    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q4_K,    SPASM_KLEN_GET_ROWS_Q4_K,    "get_rows_q4_k");
    bctx->k_get_rows_q6_k    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q6_K,    SPASM_KLEN_GET_ROWS_Q6_K,    "get_rows_q6_k");
    bctx->k_set_rows_f32_f16  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_F16,  SPASM_KLEN_SET_ROWS_F32_F16,  "set_rows_f32_f16");
    bctx->k_set_rows_f32_bf16 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_BF16, SPASM_KLEN_SET_ROWS_F32_BF16, "set_rows_f32_bf16");
    bctx->k_set_rows_f32_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_F32,  SPASM_KLEN_SET_ROWS_F32_F32,  "set_rows_f32_f32");
    bctx->k_set_rows_f32_q8_0 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_Q8_0, SPASM_KLEN_SET_ROWS_F32_Q8_0, "set_rows_f32_q8_0");
    bctx->k_set_rows_f32_q4_0 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_Q4_0, SPASM_KLEN_SET_ROWS_F32_Q4_0, "set_rows_f32_q4_0");
    bctx->k_set_rows_f32_q4_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_Q4_1, SPASM_KLEN_SET_ROWS_F32_Q4_1, "set_rows_f32_q4_1");
    bctx->k_set_rows_f32_q5_0 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_Q5_0, SPASM_KLEN_SET_ROWS_F32_Q5_0, "set_rows_f32_q5_0");
    bctx->k_set_rows_f32_q5_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_Q5_1, SPASM_KLEN_SET_ROWS_F32_Q5_1, "set_rows_f32_q5_1");
    bctx->k_swiglu_f32       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SWIGLU_F32,       SPASM_KLEN_SWIGLU_F32,       "swiglu_f32");
    bctx->k_fill_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FILL_F32,         SPASM_KLEN_FILL_F32,         "fill_f32");
    bctx->k_fill_f16         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FILL_F16,         SPASM_KLEN_FILL_F16,         "fill_f16");
    bctx->k_rope_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ROPE_F32,         SPASM_KLEN_ROPE_F32,         "rope_f32");
    bctx->k_mrope_f32        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MROPE_F32,        SPASM_KLEN_MROPE_F32,        "mrope_f32");
    bctx->k_ssm_conv_f32       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SSM_CONV_F32,       SPASM_KLEN_SSM_CONV_F32,       "ssm_conv_f32");
    bctx->k_ssm_conv_f32_tiled = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SSM_CONV_F32_TILED, SPASM_KLEN_SSM_CONV_F32_TILED, "ssm_conv_f32_tiled");
    bctx->k_gdn_128_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GATED_DELTA_NET_128_F32,         SPASM_KLEN_GATED_DELTA_NET_128_F32,         "gated_delta_net_128_f32");
    bctx->k_gdn_128_prefill_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GATED_DELTA_NET_128_PREFILL_F32, SPASM_KLEN_GATED_DELTA_NET_128_PREFILL_F32, "gated_delta_net_128_prefill_f32");
    bctx->k_gdn_gen_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GATED_DELTA_NET_GEN_F32,         SPASM_KLEN_GATED_DELTA_NET_GEN_F32,         "gated_delta_net_gen_f32");
    bctx->k_flash_attn_f16_vec       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_VEC,       SPASM_KLEN_FLASH_ATTN_F16_VEC,       "flash_attn_f16_vec");
    bctx->k_flash_attn_f16_wmma_128  = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_WMMA_128,  SPASM_KLEN_FLASH_ATTN_F16_WMMA_128,  "flash_attn_f16_wmma_128");
    bctx->k_flash_attn_f16_wmma_256  = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_WMMA_256,  SPASM_KLEN_FLASH_ATTN_F16_WMMA_256,  "flash_attn_f16_wmma_256");
    bctx->k_flash_attn_f16_wmma_512  = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_WMMA_512,  SPASM_KLEN_FLASH_ATTN_F16_WMMA_512,  "flash_attn_f16_wmma_512");
    bctx->k_flash_attn_f16_wmma_576  = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_WMMA_576,  SPASM_KLEN_FLASH_ATTN_F16_WMMA_576,  "flash_attn_f16_wmma_576");
    bctx->k_flash_attn_rdna35_wmma_128 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_RDNA35_WMMA_128, SPASM_KLEN_FLASH_ATTN_RDNA35_WMMA_128, "flash_attn_rdna35_wmma_128")
        : NULL;
    bctx->k_flash_attn_rdna35_wmma_256 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_RDNA35_WMMA_256, SPASM_KLEN_FLASH_ATTN_RDNA35_WMMA_256, "flash_attn_rdna35_wmma_256")
        : NULL;
    bctx->k_flash_attn_rdna35_wmma_512 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_RDNA35_WMMA_512, SPASM_KLEN_FLASH_ATTN_RDNA35_WMMA_512, "flash_attn_rdna35_wmma_512")
        : NULL;
    bctx->k_flash_attn_q8_0_vec      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_VEC,      SPASM_KLEN_FLASH_ATTN_Q8_0_VEC,      "flash_attn_q8_0_vec");
    bctx->k_flash_attn_q8_0_wmma_128 = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_WMMA_128, SPASM_KLEN_FLASH_ATTN_Q8_0_WMMA_128, "flash_attn_q8_0_wmma_128");
    bctx->k_flash_attn_q8_0_wmma_256 = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_WMMA_256, SPASM_KLEN_FLASH_ATTN_Q8_0_WMMA_256, "flash_attn_q8_0_wmma_256");
    bctx->k_flash_attn_q8_0_wmma_512 = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_WMMA_512, SPASM_KLEN_FLASH_ATTN_Q8_0_WMMA_512, "flash_attn_q8_0_wmma_512");
    bctx->k_flash_attn_gen_vec       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_GEN_VEC,       SPASM_KLEN_FLASH_ATTN_GEN_VEC,       "flash_attn_gen_vec");
    bctx->k_flash_attn_large_d       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_LARGE_D,       SPASM_KLEN_FLASH_ATTN_LARGE_D,       "flash_attn_large_d");
    bctx->k_flash_attn_split_reduce  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_SPLIT_REDUCE,  SPASM_KLEN_FLASH_ATTN_SPLIT_REDUCE,  "flash_attn_split_reduce");
    bctx->k_fa_sparse_compact        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FA_SPARSE_COMPACT,        SPASM_KLEN_FA_SPARSE_COMPACT,        "fa_sparse_compact");
    bctx->k_fa_top_k_to_idx          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FA_TOP_K_TO_IDX,          SPASM_KLEN_FA_TOP_K_TO_IDX,          "fa_top_k_to_idx");
    bctx->k_flash_attn_rdna35_sparse_wmma_256 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_RDNA35_SPARSE_WMMA_256, SPASM_KLEN_FLASH_ATTN_RDNA35_SPARSE_WMMA_256, "flash_attn_rdna35_sparse_wmma_256")
        : NULL;
    bctx->k_flash_attn_rdna35_sparse_wmma_512 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_RDNA35_SPARSE_WMMA_512, SPASM_KLEN_FLASH_ATTN_RDNA35_SPARSE_WMMA_512, "flash_attn_rdna35_sparse_wmma_512")
        : NULL;
    bctx->k_flash_attn_f16_rdna35_vec = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_RDNA35_VEC, SPASM_KLEN_FLASH_ATTN_F16_RDNA35_VEC, "flash_attn_f16_rdna35_vec")
        : NULL;
    bctx->k_flash_attn_f16_rdna35_gqa4_vec = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_RDNA35_GQA4_VEC, SPASM_KLEN_FLASH_ATTN_F16_RDNA35_GQA4_VEC, "flash_attn_f16_rdna35_gqa4_vec")
        : NULL;
    bctx->k_flash_attn_f16_rdna35_gqa_wmma_256 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_RDNA35_GQA_WMMA_256, SPASM_KLEN_FLASH_ATTN_F16_RDNA35_GQA_WMMA_256, "flash_attn_f16_rdna35_gqa_wmma_256")
        : NULL;
    bctx->k_flash_attn_rdna35_gqa_wmma_128 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_RDNA35_GQA_WMMA_128, SPASM_KLEN_FLASH_ATTN_RDNA35_GQA_WMMA_128, "flash_attn_rdna35_gqa_wmma_128")
        : NULL;
    bctx->k_flash_attn_f16_rdna35_gqa8_vec = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_RDNA35_GQA8_VEC, SPASM_KLEN_FLASH_ATTN_F16_RDNA35_GQA8_VEC, "flash_attn_f16_rdna35_gqa8_vec")
        : NULL;
    bctx->k_flash_attn_q8_0_rdna35_gqa8_vec = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_RDNA35_GQA8_VEC, SPASM_KLEN_FLASH_ATTN_Q8_0_RDNA35_GQA8_VEC, "flash_attn_q8_0_rdna35_gqa8_vec")
        : NULL;
    bctx->k_flash_attn_f16_rdna35_gqa6_vec = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_RDNA35_GQA6_VEC, SPASM_KLEN_FLASH_ATTN_F16_RDNA35_GQA6_VEC, "flash_attn_f16_rdna35_gqa6_vec")
        : NULL;
    bctx->k_flash_attn_q8_0_rdna35_gqa6_vec = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_RDNA35_GQA6_VEC, SPASM_KLEN_FLASH_ATTN_Q8_0_RDNA35_GQA6_VEC, "flash_attn_q8_0_rdna35_gqa6_vec")
        : NULL;
    bctx->k_flash_attn_f16_rdna35_gqa3_vec = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_RDNA35_GQA3_VEC, SPASM_KLEN_FLASH_ATTN_F16_RDNA35_GQA3_VEC, "flash_attn_f16_rdna35_gqa3_vec")
        : NULL;
    bctx->k_flash_attn_q8_0_rdna35_gqa3_vec = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_RDNA35_GQA3_VEC, SPASM_KLEN_FLASH_ATTN_Q8_0_RDNA35_GQA3_VEC, "flash_attn_q8_0_rdna35_gqa3_vec")
        : NULL;
    bctx->k_flash_attn_f16_rdna35_gqa2_vec = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_RDNA35_GQA2_VEC, SPASM_KLEN_FLASH_ATTN_F16_RDNA35_GQA2_VEC, "flash_attn_f16_rdna35_gqa2_vec")
        : NULL;
    bctx->k_mul_mat_q4_k_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_RDNA35_W64, SPASM_KLEN_MUL_MAT_Q4_K_RDNA35_W64, "mul_mat_q4_k_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_q4_k_q8_1_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_Q8_1_RDNA35_W64, SPASM_KLEN_MUL_MAT_Q4_K_Q8_1_RDNA35_W64, "mul_mat_q4_k_q8_1_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_q4_k_q8_1_mc_rdna35 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_Q8_1_MC_RDNA35, SPASM_KLEN_MUL_MAT_Q4_K_Q8_1_MC_RDNA35, "mul_mat_q4_k_q8_1_mc_rdna35")
        : NULL;
    bctx->k_mul_mat_q5_k_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_K_RDNA35_W64, SPASM_KLEN_MUL_MAT_Q5_K_RDNA35_W64, "mul_mat_q5_k_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_q6_k_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_RDNA35_W64, SPASM_KLEN_MUL_MAT_Q6_K_RDNA35_W64, "mul_mat_q6_k_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_q8_0_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_RDNA35_W64, SPASM_KLEN_MUL_MAT_Q8_0_RDNA35_W64, "mul_mat_q8_0_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_q8_0_q8_1_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_Q8_1_RDNA35_W64, SPASM_KLEN_MUL_MAT_Q8_0_Q8_1_RDNA35_W64, "mul_mat_q8_0_q8_1_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_q8_0_q8_1_smallk_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_Q8_1_SMALLK_RDNA35_W64, SPASM_KLEN_MUL_MAT_Q8_0_Q8_1_SMALLK_RDNA35_W64, "mul_mat_q8_0_q8_1_smallk_rdna35_w64")
        : NULL;
    bctx->k_scale_silu_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SCALE_SILU_Q8_1, SPASM_KLEN_SCALE_SILU_Q8_1, "scale_silu_q8_1");
    bctx->k_mul_mat_iq4_xs_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_XS_RDNA35_W64, SPASM_KLEN_MUL_MAT_IQ4_XS_RDNA35_W64, "mul_mat_iq4_xs_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_q2_k_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q2_K_RDNA35_W64, SPASM_KLEN_MUL_MAT_Q2_K_RDNA35_W64, "mul_mat_q2_k_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_f16_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16_RDNA35_W64, SPASM_KLEN_MUL_MAT_F16_RDNA35_W64, "mul_mat_f16_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_f32_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F32_RDNA35_W64, SPASM_KLEN_MUL_MAT_F32_RDNA35_W64, "mul_mat_f32_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_bf16_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_BF16_RDNA35_W64, SPASM_KLEN_MUL_MAT_BF16_RDNA35_W64, "mul_mat_bf16_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_bf16_wmma_16x16_rdna35 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_BF16_WMMA_16X16_RDNA35, SPASM_KLEN_MUL_MAT_BF16_WMMA_16X16_RDNA35, "mul_mat_bf16_wmma_16x16_rdna35")
        : NULL;
    bctx->k_mul_mat_q3_k_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q3_K_RDNA35_W64, SPASM_KLEN_MUL_MAT_Q3_K_RDNA35_W64, "mul_mat_q3_k_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_iq4_nl_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_NL_RDNA35_W64, SPASM_KLEN_MUL_MAT_IQ4_NL_RDNA35_W64, "mul_mat_iq4_nl_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_q5_0_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_0_RDNA35_W64, SPASM_KLEN_MUL_MAT_Q5_0_RDNA35_W64, "mul_mat_q5_0_rdna35_w64")
        : NULL;
    bctx->k_sub_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SUB_F32,      SPASM_KLEN_SUB_F32,      "sub_f32");
    bctx->k_div_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_DIV_F32,      SPASM_KLEN_DIV_F32,      "div_f32");
    bctx->k_binop_4d     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_BINOP_4D,     SPASM_KLEN_BINOP_4D,     "binop_4d");
    bctx->k_sqrt_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SQRT_F32,     SPASM_KLEN_SQRT_F32,     "sqrt_f32");
    bctx->k_clamp_f32    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CLAMP_F32,    SPASM_KLEN_CLAMP_F32,    "clamp_f32");
    bctx->k_repeat_f32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_REPEAT_F32,   SPASM_KLEN_REPEAT_F32,   "repeat_f32");
    bctx->k_repeat_b16   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_REPEAT_B16,   SPASM_KLEN_REPEAT_B16,   "repeat_b16");
    bctx->k_sum_rows_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SUM_ROWS_F32, SPASM_KLEN_SUM_ROWS_F32, "sum_rows_f32");
    bctx->k_add_id_f32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ADD_ID_F32,   SPASM_KLEN_ADD_ID_F32,   "add_id_f32");
    bctx->k_argsort_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ARGSORT_F32,  SPASM_KLEN_ARGSORT_F32,  "argsort_f32");
    bctx->k_argsort_bitonic_local4096 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ARGSORT_BITONIC_LOCAL4096, SPASM_KLEN_ARGSORT_BITONIC_LOCAL4096, "argsort_bitonic_local4096");
    bctx->k_argsort_bitonic_step      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ARGSORT_BITONIC_STEP,      SPASM_KLEN_ARGSORT_BITONIC_STEP,      "argsort_bitonic_step");
    bctx->k_arange_f32                = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ARANGE_F32,                SPASM_KLEN_ARANGE_F32,                "arange_f32");
    bctx->k_top_k_stage1              = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TOP_K_STAGE1,              SPASM_KLEN_TOP_K_STAGE1,              "top_k_stage1");
    bctx->k_top_k_stage2              = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TOP_K_STAGE2,              SPASM_KLEN_TOP_K_STAGE2,              "top_k_stage2");
    bctx->k_top_k_radix_f32           = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TOP_K_RADIX_F32,           SPASM_KLEN_TOP_K_RADIX_F32,           "top_k_radix_f32");
    bctx->k_top_k_mwg_hist            = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TOP_K_MWG_HIST,            SPASM_KLEN_TOP_K_MWG_HIST,            "top_k_mwg_hist");
    bctx->k_top_k_mwg_scan            = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TOP_K_MWG_SCAN,            SPASM_KLEN_TOP_K_MWG_SCAN,            "top_k_mwg_scan");
    bctx->k_top_k_mwg_filter          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TOP_K_MWG_FILTER,          SPASM_KLEN_TOP_K_MWG_FILTER,          "top_k_mwg_filter");
    bctx->k_top_k_mwg_finish          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TOP_K_MWG_FINISH,          SPASM_KLEN_TOP_K_MWG_FINISH,          "top_k_mwg_finish");
    bctx->k_sum_all                   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SUM_ALL,                   SPASM_KLEN_SUM_ALL,                   "sum_all");
    bctx->k_argmax_f32                = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ARGMAX_F32,                SPASM_KLEN_ARGMAX_F32,                "argmax_f32");
    bctx->k_count_equal_i32           = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_COUNT_EQUAL_I32,           SPASM_KLEN_COUNT_EQUAL_I32,           "count_equal_i32");
    bctx->k_top_k_mask                = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TOP_K_MASK,                SPASM_KLEN_TOP_K_MASK,                "top_k_mask");
    bctx->k_diag                      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_DIAG,                      SPASM_KLEN_DIAG,                      "diag");
    bctx->k_roll_f32                  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ROLL_F32,                  SPASM_KLEN_ROLL_F32,                  "roll_f32");
    bctx->k_out_prod                  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_OUT_PROD,                  SPASM_KLEN_OUT_PROD,                  "out_prod");
    bctx->k_ssm_scan_f32              = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SSM_SCAN_F32,              SPASM_KLEN_SSM_SCAN_F32,              "ssm_scan_f32");
    bctx->k_tri                       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TRI,                       SPASM_KLEN_TRI,                       "tri");
    bctx->k_cumsum_f32                = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CUMSUM_F32,                SPASM_KLEN_CUMSUM_F32,                "cumsum_f32");
    bctx->k_solve_tri_f32             = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SOLVE_TRI_F32,             SPASM_KLEN_SOLVE_TRI_F32,             "solve_tri_f32");
    bctx->k_gdn_ext_f32               = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GATED_DELTA_NET_EXT_F32,     SPASM_KLEN_GATED_DELTA_NET_EXT_F32,     "gated_delta_net_ext_f32");
    bctx->k_gdn_128_ext_f32           = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GATED_DELTA_NET_128_EXT_F32, SPASM_KLEN_GATED_DELTA_NET_128_EXT_F32, "gated_delta_net_128_ext_f32");
    bctx->k_rwkv_wkv6_f32             = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RWKV_WKV6_F32,             SPASM_KLEN_RWKV_WKV6_F32,             "rwkv_wkv6_f32");
    bctx->k_gla_f32                   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GLA_F32,                   SPASM_KLEN_GLA_F32,                   "gla_f32");
    bctx->k_rwkv_wkv7_f32             = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RWKV_WKV7_F32,             SPASM_KLEN_RWKV_WKV7_F32,             "rwkv_wkv7_f32");
    bctx->k_dsv4_hc_comb_f32          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_DSV4_HC_COMB_F32,          SPASM_KLEN_DSV4_HC_COMB_F32,          "dsv4_hc_comb_f32");
    bctx->k_dsv4_hc_pre_f32           = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_DSV4_HC_PRE_F32,           SPASM_KLEN_DSV4_HC_PRE_F32,           "dsv4_hc_pre_f32");
    bctx->k_dsv4_hc_pre_q8_1_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_DSV4_HC_PRE_Q8_1_RDNA35_W64, SPASM_KLEN_DSV4_HC_PRE_Q8_1_RDNA35_W64, "dsv4_hc_pre_q8_1_rdna35_w64")
        : NULL;
    bctx->k_dsv4_hc_post_f32          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_DSV4_HC_POST_F32,          SPASM_KLEN_DSV4_HC_POST_F32,          "dsv4_hc_post_f32");
    bctx->k_lightning_indexer         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_LIGHTNING_INDEXER,         SPASM_KLEN_LIGHTNING_INDEXER,         "lightning_indexer");
    bctx->k_lightning_indexer_wmma    = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_LIGHTNING_INDEXER_WMMA,    SPASM_KLEN_LIGHTNING_INDEXER_WMMA,    "lightning_indexer_wmma");
    bctx->k_lightning_indexer_rdna35_wmma = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_LIGHTNING_INDEXER_RDNA35_WMMA, SPASM_KLEN_LIGHTNING_INDEXER_RDNA35_WMMA, "lightning_indexer_rdna35_wmma")
        : NULL;
    bctx->k_lightning_indexer_rdna35_vec = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_LIGHTNING_INDEXER_RDNA35_VEC, SPASM_KLEN_LIGHTNING_INDEXER_RDNA35_VEC, "lightning_indexer_rdna35_vec")
        : NULL;
    bctx->k_im2col                    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_IM2COL,                    SPASM_KLEN_IM2COL,                    "im2col");
    bctx->k_im2col_1d_flat            = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_IM2COL_1D_FLAT,            SPASM_KLEN_IM2COL_1D_FLAT,            "im2col_1d_flat");
    bctx->k_col2im_1d                 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_COL2IM_1D,                 SPASM_KLEN_COL2IM_1D,                 "col2im_1d");
    bctx->k_conv_nd                   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CONV_ND,                   SPASM_KLEN_CONV_ND,                   "conv_nd");
    bctx->k_conv_2d_dw                = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CONV_2D_DW,                SPASM_KLEN_CONV_2D_DW,                "conv_2d_dw");
    bctx->k_conv_transpose_nd         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CONV_TRANSPOSE_ND,         SPASM_KLEN_CONV_TRANSPOSE_ND,         "conv_transpose_nd");
    bctx->k_pool_nd                   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_POOL_ND,                   SPASM_KLEN_POOL_ND,                   "pool_nd");
    bctx->k_group_norm_f32            = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GROUP_NORM_F32,            SPASM_KLEN_GROUP_NORM_F32,            "group_norm_f32");
    bctx->k_upscale_f32               = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_UPSCALE_F32,               SPASM_KLEN_UPSCALE_F32,               "upscale_f32");
    bctx->k_pad_reflect_1d_f32        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_PAD_REFLECT_1D_F32,        SPASM_KLEN_PAD_REFLECT_1D_F32,        "pad_reflect_1d_f32");
    bctx->k_timestep_embedding_f32    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TIMESTEP_EMBEDDING_F32,    SPASM_KLEN_TIMESTEP_EMBEDDING_F32,    "timestep_embedding_f32");
    bctx->k_rope_ext                  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ROPE_EXT,                  SPASM_KLEN_ROPE_EXT,                  "rope_ext");
    bctx->k_get_rows_back             = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_BACK,             SPASM_KLEN_GET_ROWS_BACK,             "get_rows_back");
    bctx->k_repeat_back_f32           = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_REPEAT_BACK_F32,           SPASM_KLEN_REPEAT_BACK_F32,           "repeat_back_f32");
    bctx->k_silu_back                 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SILU_BACK,                 SPASM_KLEN_SILU_BACK,                 "silu_back");
    bctx->k_rms_norm_back_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_BACK_F32,         SPASM_KLEN_RMS_NORM_BACK_F32,         "rms_norm_back_f32");
    bctx->k_soft_max_back_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SOFT_MAX_BACK_F32,         SPASM_KLEN_SOFT_MAX_BACK_F32,         "soft_max_back_f32");
    bctx->k_ce_loss_row_f32           = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CROSS_ENTROPY_LOSS_ROW_F32,  SPASM_KLEN_CROSS_ENTROPY_LOSS_ROW_F32,  "cross_entropy_loss_row_f32");
    bctx->k_ce_loss_back_f32          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CROSS_ENTROPY_LOSS_BACK_F32, SPASM_KLEN_CROSS_ENTROPY_LOSS_BACK_F32, "cross_entropy_loss_back_f32");
    bctx->k_opt_step_adamw_f32        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_OPT_STEP_ADAMW_F32,        SPASM_KLEN_OPT_STEP_ADAMW_F32,        "opt_step_adamw_f32");
    bctx->k_opt_step_sgd_f32          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_OPT_STEP_SGD_F32,          SPASM_KLEN_OPT_STEP_SGD_F32,          "opt_step_sgd_f32");
    bctx->k_mul_mat_id_f32       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_F32,       SPASM_KLEN_MUL_MAT_ID_F32,       "mul_mat_id_f32");
    bctx->k_mul_mat_id_f16       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_F16,       SPASM_KLEN_MUL_MAT_ID_F16,       "mul_mat_id_f16");
    bctx->k_mul_mat_id_f16_vec   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_F16_VEC,   SPASM_KLEN_MUL_MAT_ID_F16_VEC,   "mul_mat_id_f16_vec");
    bctx->k_mul_mat_id_q8_0      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q8_0,      SPASM_KLEN_MUL_MAT_ID_Q8_0,      "mul_mat_id_q8_0");
    bctx->k_mul_mat_id_q8_0_vec4 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q8_0_VEC4, SPASM_KLEN_MUL_MAT_ID_Q8_0_VEC4, "mul_mat_id_q8_0_vec4");
    bctx->k_mul_mat_id_q4_0      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_0,      SPASM_KLEN_MUL_MAT_ID_Q4_0,      "mul_mat_id_q4_0");
    bctx->k_mul_mat_id_q4_0_vec8 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_0_VEC8, SPASM_KLEN_MUL_MAT_ID_Q4_0_VEC8, "mul_mat_id_q4_0_vec8");
    bctx->k_mul_mat_id_q4_0_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_0_Q8_1, SPASM_KLEN_MUL_MAT_ID_Q4_0_Q8_1, "mul_mat_id_q4_0_q8_1");
    bctx->k_mul_mat_id_q4_k_vec  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_K_VEC,  SPASM_KLEN_MUL_MAT_ID_Q4_K_VEC,  "mul_mat_id_q4_k_vec");
    bctx->k_mul_mat_id_q4_k_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_K_Q8_1, SPASM_KLEN_MUL_MAT_ID_Q4_K_Q8_1, "mul_mat_id_q4_k_q8_1");
    bctx->k_mul_mat_id_q6_k_vec  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_VEC,  SPASM_KLEN_MUL_MAT_ID_Q6_K_VEC,  "mul_mat_id_q6_k_vec");
    bctx->k_mul_mat_id_q6_k_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_Q8_1, SPASM_KLEN_MUL_MAT_ID_Q6_K_Q8_1, "mul_mat_id_q6_k_q8_1");
    bctx->k_get_rows_bf16   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_BF16,   SPASM_KLEN_GET_ROWS_BF16,   "get_rows_bf16");
    bctx->k_get_rows_q5_k   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q5_K,   SPASM_KLEN_GET_ROWS_Q5_K,   "get_rows_q5_k");
    bctx->k_get_rows_q3_k   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q3_K,   SPASM_KLEN_GET_ROWS_Q3_K,   "get_rows_q3_k");
    bctx->k_get_rows_q2_k   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q2_K,   SPASM_KLEN_GET_ROWS_Q2_K,   "get_rows_q2_k");
    bctx->k_get_rows_iq4_xs = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ4_XS, SPASM_KLEN_GET_ROWS_IQ4_XS, "get_rows_iq4_xs");
    bctx->k_get_rows_mxfp4  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_MXFP4,  SPASM_KLEN_GET_ROWS_MXFP4,  "get_rows_mxfp4");
    bctx->k_mul_mat_bf16        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_BF16,        SPASM_KLEN_MUL_MAT_BF16,        "mul_mat_bf16");
    bctx->k_mul_mat_bf16_vec    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_BF16_VEC,    SPASM_KLEN_MUL_MAT_BF16_VEC,    "mul_mat_bf16_vec");
    bctx->k_mul_mat_bf16_vec4   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_BF16_VEC4,   SPASM_KLEN_MUL_MAT_BF16_VEC4,   "mul_mat_bf16_vec4");
    bctx->k_mul_mat_bf16_wmma   = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_BF16_WMMA,   SPASM_KLEN_MUL_MAT_BF16_WMMA,   "mul_mat_bf16_wmma");
    bctx->k_mul_mat_bf16_wmma_lg = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_BF16_WMMA_LG, SPASM_KLEN_MUL_MAT_BF16_WMMA_LG, "mul_mat_bf16_wmma_lg");
    bctx->k_mul_mat_q5_k_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_K_Q8_1,      SPASM_KLEN_MUL_MAT_Q5_K_Q8_1,      "mul_mat_q5_k_q8_1");
    bctx->k_mul_mat_q5_k_q8_1_mc   = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_K_Q8_1_MC,   SPASM_KLEN_MUL_MAT_Q5_K_Q8_1_MC,   "mul_mat_q5_k_q8_1_mc");
    bctx->k_mul_mat_q5_k_q8_1_v8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_K_Q8_1_V8,   SPASM_KLEN_MUL_MAT_Q5_K_Q8_1_V8,   "mul_mat_q5_k_q8_1_v8");
    bctx->k_mul_mat_q3_k_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q3_K_Q8_1,      SPASM_KLEN_MUL_MAT_Q3_K_Q8_1,      "mul_mat_q3_k_q8_1");
    bctx->k_mul_mat_q2_k_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q2_K_Q8_1,      SPASM_KLEN_MUL_MAT_Q2_K_Q8_1,      "mul_mat_q2_k_q8_1");
    bctx->k_mul_mat_iq4_xs_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_XS_Q8_1,    SPASM_KLEN_MUL_MAT_IQ4_XS_Q8_1,    "mul_mat_iq4_xs_q8_1");
    bctx->k_mul_mat_iq4_xs_q8_1_mc = load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_XS_Q8_1_MC, SPASM_KLEN_MUL_MAT_IQ4_XS_Q8_1_MC, "mul_mat_iq4_xs_q8_1_mc");
    bctx->k_mul_mat_iq4_xs_q8_1_v8 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_XS_Q8_1_V8, SPASM_KLEN_MUL_MAT_IQ4_XS_Q8_1_V8, "mul_mat_iq4_xs_q8_1_v8");
    bctx->k_mul_mat_mxfp4_q8_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_MXFP4_Q8_1,  SPASM_KLEN_MUL_MAT_MXFP4_Q8_1,  "mul_mat_mxfp4_q8_1");
    bctx->k_mul_mat_id_bf16        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_BF16,        SPASM_KLEN_MUL_MAT_ID_BF16,        "mul_mat_id_bf16");
    bctx->k_mul_mat_id_bf16_vec    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_BF16_VEC,    SPASM_KLEN_MUL_MAT_ID_BF16_VEC,    "mul_mat_id_bf16_vec");
    bctx->k_mul_mat_id_q5_k_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_K_Q8_1,      SPASM_KLEN_MUL_MAT_ID_Q5_K_Q8_1,      "mul_mat_id_q5_k_q8_1");
    bctx->k_mul_mat_id_q3_k_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q3_K_Q8_1,      SPASM_KLEN_MUL_MAT_ID_Q3_K_Q8_1,      "mul_mat_id_q3_k_q8_1");
    bctx->k_mul_mat_id_q2_k_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q2_K_Q8_1,      SPASM_KLEN_MUL_MAT_ID_Q2_K_Q8_1,      "mul_mat_id_q2_k_q8_1");
    bctx->k_mul_mat_id_q5_k_q8_1_k512 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_K_Q8_1_K512, SPASM_KLEN_MUL_MAT_ID_Q5_K_Q8_1_K512, "mul_mat_id_q5_k_q8_1_k512");
    bctx->k_mul_mat_id_q6_k_q8_1_k512 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_Q8_1_K512, SPASM_KLEN_MUL_MAT_ID_Q6_K_Q8_1_K512, "mul_mat_id_q6_k_q8_1_k512");
    bctx->k_mul_mat_id_iq4_xs_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_XS_Q8_1, SPASM_KLEN_MUL_MAT_ID_IQ4_XS_Q8_1, "mul_mat_id_iq4_xs_q8_1");
    bctx->k_mul_mat_id_mxfp4_q8_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_MXFP4_Q8_1,  SPASM_KLEN_MUL_MAT_ID_MXFP4_Q8_1,  "mul_mat_id_mxfp4_q8_1");
    bctx->k_tanh_f32               = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TANH_F32,               SPASM_KLEN_TANH_F32,               "tanh_f32");
    bctx->k_gelu_f32               = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GELU_F32,               SPASM_KLEN_GELU_F32,               "gelu_f32");
    bctx->k_log_f32                = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_LOG_F32,                SPASM_KLEN_LOG_F32,                "log_f32");
    bctx->k_cpy_i32_f32            = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_I32_F32,            SPASM_KLEN_CPY_I32_F32,            "cpy_i32_f32");
    bctx->k_geglu_f32              = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GEGLU_F32,              SPASM_KLEN_GEGLU_F32,              "geglu_f32");
    bctx->k_swiglu_oai_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SWIGLU_OAI_F32,         SPASM_KLEN_SWIGLU_OAI_F32,         "swiglu_oai_f32");
    bctx->k_pad_f32                = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_PAD_F32,                SPASM_KLEN_PAD_F32,                "pad_f32");
    bctx->k_mul_mat_id_scale_f32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_SCALE_F32,   SPASM_KLEN_MUL_MAT_ID_SCALE_F32,   "mul_mat_id_scale_f32");
    bctx->k_flash_attn_q8_0_vec_512 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_VEC_512, SPASM_KLEN_FLASH_ATTN_Q8_0_VEC_512, "flash_attn_q8_0_vec_512");
    bctx->k_flash_attn_gqa8_vec_64  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_GQA8_VEC_64,  SPASM_KLEN_FLASH_ATTN_GQA8_VEC_64,  "flash_attn_gqa8_vec_64");
    bctx->k_flash_attn_gqa8_vec_128 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_GQA8_VEC_128, SPASM_KLEN_FLASH_ATTN_GQA8_VEC_128, "flash_attn_gqa8_vec_128");
    bctx->k_flash_attn_gqa8_vec     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_GQA8_VEC,     SPASM_KLEN_FLASH_ATTN_GQA8_VEC,     "flash_attn_gqa8_vec");
    bctx->k_flash_attn_gqa8_vec_512 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_GQA8_VEC_512, SPASM_KLEN_FLASH_ATTN_GQA8_VEC_512, "flash_attn_gqa8_vec_512");
    bctx->k_flash_attn_gqa_wmma_256 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_RDNA35_GQA_WMMA_256, SPASM_KLEN_FLASH_ATTN_RDNA35_GQA_WMMA_256, "flash_attn_rdna35_gqa_wmma_256")
        : load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_GQA_WMMA_256, SPASM_KLEN_FLASH_ATTN_GQA_WMMA_256, "flash_attn_gqa_wmma_256");
    bctx->k_flash_attn_gqa_wmma_512 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_RDNA35_GQA_WMMA_512, SPASM_KLEN_FLASH_ATTN_RDNA35_GQA_WMMA_512, "flash_attn_rdna35_gqa_wmma_512")
        : load_wmma_r4_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_GQA_WMMA_512, SPASM_KLEN_FLASH_ATTN_GQA_WMMA_512, "flash_attn_gqa_wmma_512");
    bctx->k_get_rows_q4_1          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q4_1,          SPASM_KLEN_GET_ROWS_Q4_1,          "get_rows_q4_1");
    bctx->k_get_rows_q5_0          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q5_0,          SPASM_KLEN_GET_ROWS_Q5_0,          "get_rows_q5_0");
    bctx->k_get_rows_q5_1          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q5_1,          SPASM_KLEN_GET_ROWS_Q5_1,          "get_rows_q5_1");
    bctx->k_get_rows_iq4_nl        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ4_NL,        SPASM_KLEN_GET_ROWS_IQ4_NL,        "get_rows_iq4_nl");
    bctx->k_get_rows_nvfp4         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_NVFP4,         SPASM_KLEN_GET_ROWS_NVFP4,         "get_rows_nvfp4");
    bctx->k_get_rows_q1_0          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q1_0,          SPASM_KLEN_GET_ROWS_Q1_0,          "get_rows_q1_0");
    bctx->k_get_rows_q2_0          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q2_0,          SPASM_KLEN_GET_ROWS_Q2_0,          "get_rows_q2_0");
    bctx->k_get_rows_tq1_0         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_TQ1_0,         SPASM_KLEN_GET_ROWS_TQ1_0,         "get_rows_tq1_0");
    bctx->k_get_rows_tq2_0         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_TQ2_0,         SPASM_KLEN_GET_ROWS_TQ2_0,         "get_rows_tq2_0");
    bctx->k_get_rows_iq2_xxs       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ2_XXS,       SPASM_KLEN_GET_ROWS_IQ2_XXS,       "get_rows_iq2_xxs");
    bctx->k_get_rows_iq2_xs        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ2_XS,        SPASM_KLEN_GET_ROWS_IQ2_XS,        "get_rows_iq2_xs");
    bctx->k_get_rows_iq2_s         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ2_S,         SPASM_KLEN_GET_ROWS_IQ2_S,         "get_rows_iq2_s");
    bctx->k_get_rows_iq3_xxs       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ3_XXS,       SPASM_KLEN_GET_ROWS_IQ3_XXS,       "get_rows_iq3_xxs");
    bctx->k_get_rows_iq3_s         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ3_S,         SPASM_KLEN_GET_ROWS_IQ3_S,         "get_rows_iq3_s");
    bctx->k_get_rows_iq1_s         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ1_S,         SPASM_KLEN_GET_ROWS_IQ1_S,         "get_rows_iq1_s");
    bctx->k_get_rows_iq1_m         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ1_M,         SPASM_KLEN_GET_ROWS_IQ1_M,         "get_rows_iq1_m");
    bctx->k_mul_mat_q4_1_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_1_Q8_1,      SPASM_KLEN_MUL_MAT_Q4_1_Q8_1,      "mul_mat_q4_1_q8_1");
    bctx->k_mul_mat_q5_0_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_0_Q8_1,      SPASM_KLEN_MUL_MAT_Q5_0_Q8_1,      "mul_mat_q5_0_q8_1");
    bctx->k_mul_mat_q5_1_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_1_Q8_1,      SPASM_KLEN_MUL_MAT_Q5_1_Q8_1,      "mul_mat_q5_1_q8_1");
    bctx->k_mul_mat_iq4_nl_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_NL_Q8_1,    SPASM_KLEN_MUL_MAT_IQ4_NL_Q8_1,    "mul_mat_iq4_nl_q8_1");
    bctx->k_mul_mat_nvfp4_q8_1     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_NVFP4_Q8_1,     SPASM_KLEN_MUL_MAT_NVFP4_Q8_1,     "mul_mat_nvfp4_q8_1");
    bctx->k_mul_mat_q1_0_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q1_0_Q8_1,      SPASM_KLEN_MUL_MAT_Q1_0_Q8_1,      "mul_mat_q1_0_q8_1");
    bctx->k_mul_mat_q2_0_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q2_0_Q8_1,      SPASM_KLEN_MUL_MAT_Q2_0_Q8_1,      "mul_mat_q2_0_q8_1");
    bctx->k_mul_mat_tq1_0_q8_1     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_TQ1_0_Q8_1,     SPASM_KLEN_MUL_MAT_TQ1_0_Q8_1,     "mul_mat_tq1_0_q8_1");
    bctx->k_mul_mat_tq2_0_q8_1     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_TQ2_0_Q8_1,     SPASM_KLEN_MUL_MAT_TQ2_0_Q8_1,     "mul_mat_tq2_0_q8_1");
    bctx->k_mul_mat_iq2_xxs_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ2_XXS_Q8_1,   SPASM_KLEN_MUL_MAT_IQ2_XXS_Q8_1,   "mul_mat_iq2_xxs_q8_1");
    bctx->k_mul_mat_iq2_xs_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ2_XS_Q8_1,    SPASM_KLEN_MUL_MAT_IQ2_XS_Q8_1,    "mul_mat_iq2_xs_q8_1");
    bctx->k_mul_mat_iq2_s_q8_1     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ2_S_Q8_1,     SPASM_KLEN_MUL_MAT_IQ2_S_Q8_1,     "mul_mat_iq2_s_q8_1");
    bctx->k_mul_mat_iq3_xxs_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ3_XXS_Q8_1,   SPASM_KLEN_MUL_MAT_IQ3_XXS_Q8_1,   "mul_mat_iq3_xxs_q8_1");
    bctx->k_mul_mat_iq3_s_q8_1     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ3_S_Q8_1,     SPASM_KLEN_MUL_MAT_IQ3_S_Q8_1,     "mul_mat_iq3_s_q8_1");
    bctx->k_mul_mat_iq1_s_q8_1     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ1_S_Q8_1,     SPASM_KLEN_MUL_MAT_IQ1_S_Q8_1,     "mul_mat_iq1_s_q8_1");
    bctx->k_mul_mat_iq1_m_q8_1     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ1_M_Q8_1,     SPASM_KLEN_MUL_MAT_IQ1_M_Q8_1,     "mul_mat_iq1_m_q8_1");
    bctx->k_mul_mat_id_q4_1_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_1_Q8_1,   SPASM_KLEN_MUL_MAT_ID_Q4_1_Q8_1,   "mul_mat_id_q4_1_q8_1");
    bctx->k_mul_mat_id_q5_0_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_0_Q8_1,   SPASM_KLEN_MUL_MAT_ID_Q5_0_Q8_1,   "mul_mat_id_q5_0_q8_1");
    bctx->k_mul_mat_id_q5_1_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_1_Q8_1,   SPASM_KLEN_MUL_MAT_ID_Q5_1_Q8_1,   "mul_mat_id_q5_1_q8_1");
    bctx->k_mul_mat_id_iq4_nl_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_NL_Q8_1, SPASM_KLEN_MUL_MAT_ID_IQ4_NL_Q8_1, "mul_mat_id_iq4_nl_q8_1");
    bctx->k_mul_mat_id_nvfp4_q8_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_NVFP4_Q8_1,  SPASM_KLEN_MUL_MAT_ID_NVFP4_Q8_1,  "mul_mat_id_nvfp4_q8_1");
    bctx->k_mul_mat_id_q1_0_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q1_0_Q8_1,   SPASM_KLEN_MUL_MAT_ID_Q1_0_Q8_1,   "mul_mat_id_q1_0_q8_1");
    bctx->k_mul_mat_id_q2_0_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q2_0_Q8_1,   SPASM_KLEN_MUL_MAT_ID_Q2_0_Q8_1,   "mul_mat_id_q2_0_q8_1");
    bctx->k_mul_mat_id_tq1_0_q8_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_TQ1_0_Q8_1,  SPASM_KLEN_MUL_MAT_ID_TQ1_0_Q8_1,  "mul_mat_id_tq1_0_q8_1");
    bctx->k_mul_mat_id_tq2_0_q8_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_TQ2_0_Q8_1,  SPASM_KLEN_MUL_MAT_ID_TQ2_0_Q8_1,  "mul_mat_id_tq2_0_q8_1");
    bctx->k_mul_mat_id_iq2_xxs_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ2_XXS_Q8_1, SPASM_KLEN_MUL_MAT_ID_IQ2_XXS_Q8_1, "mul_mat_id_iq2_xxs_q8_1");
    bctx->k_mul_mat_id_iq2_xs_q8_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ2_XS_Q8_1,  SPASM_KLEN_MUL_MAT_ID_IQ2_XS_Q8_1,  "mul_mat_id_iq2_xs_q8_1");
    bctx->k_mul_mat_id_iq2_s_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ2_S_Q8_1,   SPASM_KLEN_MUL_MAT_ID_IQ2_S_Q8_1,   "mul_mat_id_iq2_s_q8_1");
    bctx->k_mul_mat_id_iq3_xxs_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ3_XXS_Q8_1, SPASM_KLEN_MUL_MAT_ID_IQ3_XXS_Q8_1, "mul_mat_id_iq3_xxs_q8_1");
    bctx->k_mul_mat_id_iq3_s_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ3_S_Q8_1,   SPASM_KLEN_MUL_MAT_ID_IQ3_S_Q8_1,   "mul_mat_id_iq3_s_q8_1");
    bctx->k_mul_mat_id_iq1_s_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ1_S_Q8_1,   SPASM_KLEN_MUL_MAT_ID_IQ1_S_Q8_1,   "mul_mat_id_iq1_s_q8_1");
    bctx->k_mul_mat_id_iq1_m_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ1_M_Q8_1,   SPASM_KLEN_MUL_MAT_ID_IQ1_M_Q8_1,   "mul_mat_id_iq1_m_q8_1");
    bctx->k_moe_group_ids               = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MOE_GROUP_IDS,               SPASM_KLEN_MOE_GROUP_IDS,               "moe_group_ids");
    bctx->k_mul_mat_id_mxfp4_q8_1_grp8  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_MXFP4_Q8_1_GRP8,  SPASM_KLEN_MUL_MAT_ID_MXFP4_Q8_1_GRP8,  "mul_mat_id_mxfp4_q8_1_grp8");
    bctx->k_mul_mat_id_iq4_xs_q8_1_grp8 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_XS_Q8_1_GRP8, SPASM_KLEN_MUL_MAT_ID_IQ4_XS_Q8_1_GRP8, "mul_mat_id_iq4_xs_q8_1_grp8");
    bctx->k_mul_mat_id_q4_k_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_K_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q4_K_Q8_1_GRP8,   "mul_mat_id_q4_k_q8_1_grp8");
    bctx->k_mul_mat_id_q4_k_q8_1_grp8_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_K_Q8_1_GRP8_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_Q4_K_Q8_1_GRP8_RDNA35_W64, "mul_mat_id_q4_k_q8_1_grp8_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_q6_k_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q6_K_Q8_1_GRP8,   "mul_mat_id_q6_k_q8_1_grp8");
    bctx->k_mul_mat_id_q5_k_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_K_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q5_K_Q8_1_GRP8,   "mul_mat_id_q5_k_q8_1_grp8");
    bctx->k_mul_mat_id_q5_k_q8_1_grp8_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_K_Q8_1_GRP8_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_Q5_K_Q8_1_GRP8_RDNA35_W64, "mul_mat_id_q5_k_q8_1_grp8_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_q5_k_k512_grp8_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_K_K512_GRP8_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_Q5_K_K512_GRP8_RDNA35_W64, "mul_mat_id_q5_k_k512_grp8_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_q2_k_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q2_K_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q2_K_Q8_1_GRP8,   "mul_mat_id_q2_k_q8_1_grp8");
    bctx->k_mul_mat_id_q3_k_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q3_K_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q3_K_Q8_1_GRP8,   "mul_mat_id_q3_k_q8_1_grp8");
    bctx->k_mul_mat_id_nvfp4_q8_1_grp8  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_NVFP4_Q8_1_GRP8,  SPASM_KLEN_MUL_MAT_ID_NVFP4_Q8_1_GRP8,  "mul_mat_id_nvfp4_q8_1_grp8");
    bctx->k_mul_mat_id_q8_0_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q8_0_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q8_0_Q8_1_GRP8,   "mul_mat_id_q8_0_q8_1_grp8");
    bctx->k_mul_mat_id_q5_0_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_0_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q5_0_Q8_1_GRP8,   "mul_mat_id_q5_0_q8_1_grp8");
    bctx->k_mul_mat_id_q4_0_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_0_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q4_0_Q8_1_GRP8,   "mul_mat_id_q4_0_q8_1_grp8");
    bctx->k_mul_mat_id_iq4_nl_q8_1_grp8 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_NL_Q8_1_GRP8, SPASM_KLEN_MUL_MAT_ID_IQ4_NL_Q8_1_GRP8, "mul_mat_id_iq4_nl_q8_1_grp8");
    bctx->k_mul_mat_q5_0_wmma           = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_0_WMMA,           SPASM_KLEN_MUL_MAT_Q5_0_WMMA,           "mul_mat_q5_0_wmma");
    bctx->k_mul_mat_q5_0_wmma_lg        = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_0_WMMA_LG,        SPASM_KLEN_MUL_MAT_Q5_0_WMMA_LG,        "mul_mat_q5_0_wmma_lg");
    bctx->k_mul_mat_iq4_nl_wmma         = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_NL_WMMA,         SPASM_KLEN_MUL_MAT_IQ4_NL_WMMA,         "mul_mat_iq4_nl_wmma");
    bctx->k_mul_mat_iq4_nl_wmma_lg      = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_NL_WMMA_LG,      SPASM_KLEN_MUL_MAT_IQ4_NL_WMMA_LG,      "mul_mat_iq4_nl_wmma_lg");
    bctx->k_mul_mat_mxfp4_wmma          = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_MXFP4_WMMA,          SPASM_KLEN_MUL_MAT_MXFP4_WMMA,          "mul_mat_mxfp4_wmma");
    bctx->k_mul_mat_mxfp4_wmma_lg       = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_MXFP4_WMMA_LG,       SPASM_KLEN_MUL_MAT_MXFP4_WMMA_LG,       "mul_mat_mxfp4_wmma_lg");
    bctx->k_mul_mat_nvfp4_wmma          = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_NVFP4_WMMA,          SPASM_KLEN_MUL_MAT_NVFP4_WMMA,          "mul_mat_nvfp4_wmma");
    bctx->k_mul_mat_nvfp4_wmma_lg       = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_NVFP4_WMMA_LG,       SPASM_KLEN_MUL_MAT_NVFP4_WMMA_LG,       "mul_mat_nvfp4_wmma_lg");
    bctx->k_mul_mat_q5_k_wmma           = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_K_WMMA,           SPASM_KLEN_MUL_MAT_Q5_K_WMMA,           "mul_mat_q5_k_wmma");
    bctx->k_mul_mat_q5_k_wmma_lg        = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_K_WMMA_LG,        SPASM_KLEN_MUL_MAT_Q5_K_WMMA_LG,        "mul_mat_q5_k_wmma_lg");
    bctx->k_mul_mat_q2_k_wmma           = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q2_K_WMMA,           SPASM_KLEN_MUL_MAT_Q2_K_WMMA,           "mul_mat_q2_k_wmma");
    bctx->k_mul_mat_q2_k_wmma_lg        = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q2_K_WMMA_LG,        SPASM_KLEN_MUL_MAT_Q2_K_WMMA_LG,        "mul_mat_q2_k_wmma_lg");
    bctx->k_mul_mat_q3_k_wmma           = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q3_K_WMMA,           SPASM_KLEN_MUL_MAT_Q3_K_WMMA,           "mul_mat_q3_k_wmma");
    bctx->k_mul_mat_q3_k_wmma_lg        = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q3_K_WMMA_LG,        SPASM_KLEN_MUL_MAT_Q3_K_WMMA_LG,        "mul_mat_q3_k_wmma_lg");
    bctx->k_mul_mat_iq4_xs_wmma         = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_XS_WMMA,         SPASM_KLEN_MUL_MAT_IQ4_XS_WMMA,         "mul_mat_iq4_xs_wmma");
    bctx->k_mul_mat_iq4_xs_wmma_lg      = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_XS_WMMA_LG,      SPASM_KLEN_MUL_MAT_IQ4_XS_WMMA_LG,      "mul_mat_iq4_xs_wmma_lg");
    bctx->k_mul_mat_iq4_xs_wmma_128x64  = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_XS_WMMA_128X64,  SPASM_KLEN_MUL_MAT_IQ4_XS_WMMA_128X64,  "mul_mat_iq4_xs_wmma_128x64");
    bctx->k_mul_mat_iq4_xs_wmma_64x128  = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_XS_WMMA_64X128,  SPASM_KLEN_MUL_MAT_IQ4_XS_WMMA_64X128,  "mul_mat_iq4_xs_wmma_64x128");
    bctx->k_moe_group_ids_32            = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MOE_GROUP_IDS_32,            SPASM_KLEN_MOE_GROUP_IDS_32,            "moe_group_ids_32");
    bctx->k_moe_group_ids_64            = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MOE_GROUP_IDS_64,            SPASM_KLEN_MOE_GROUP_IDS_64,            "moe_group_ids_64");
    bctx->k_mul_mat_id_q8_0_wmma32      = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q8_0_WMMA32,      SPASM_KLEN_MUL_MAT_ID_Q8_0_WMMA32,      "mul_mat_id_q8_0_wmma32");
    bctx->k_mul_mat_id_q4_0_wmma32      = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_0_WMMA32,      SPASM_KLEN_MUL_MAT_ID_Q4_0_WMMA32,      "mul_mat_id_q4_0_wmma32");
    bctx->k_mul_mat_id_q5_0_wmma32      = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_0_WMMA32,      SPASM_KLEN_MUL_MAT_ID_Q5_0_WMMA32,      "mul_mat_id_q5_0_wmma32");
    bctx->k_mul_mat_id_iq4_nl_wmma32    = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_NL_WMMA32,    SPASM_KLEN_MUL_MAT_ID_IQ4_NL_WMMA32,    "mul_mat_id_iq4_nl_wmma32");
    bctx->k_mul_mat_id_mxfp4_wmma32     = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_MXFP4_WMMA32,     SPASM_KLEN_MUL_MAT_ID_MXFP4_WMMA32,     "mul_mat_id_mxfp4_wmma32");
    bctx->k_mul_mat_id_mxfp4_wmma64     = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_MXFP4_WMMA64,     SPASM_KLEN_MUL_MAT_ID_MXFP4_WMMA64,     "mul_mat_id_mxfp4_wmma64");
    bctx->k_mul_mat_id_nvfp4_wmma32     = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_NVFP4_WMMA32,     SPASM_KLEN_MUL_MAT_ID_NVFP4_WMMA32,     "mul_mat_id_nvfp4_wmma32");
    bctx->k_mul_mat_id_nvfp4_wmma64     = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_NVFP4_WMMA64,     SPASM_KLEN_MUL_MAT_ID_NVFP4_WMMA64,     "mul_mat_id_nvfp4_wmma64");
    bctx->k_mul_mat_id_q4_k_wmma32      = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_K_WMMA32,      SPASM_KLEN_MUL_MAT_ID_Q4_K_WMMA32,      "mul_mat_id_q4_k_wmma32");
    bctx->k_mul_mat_id_q5_k_wmma32      = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_K_WMMA32,      SPASM_KLEN_MUL_MAT_ID_Q5_K_WMMA32,      "mul_mat_id_q5_k_wmma32");
    bctx->k_mul_mat_id_q2_k_wmma32      = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q2_K_WMMA32,      SPASM_KLEN_MUL_MAT_ID_Q2_K_WMMA32,      "mul_mat_id_q2_k_wmma32");
    bctx->k_mul_mat_id_q3_k_wmma32      = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q3_K_WMMA32,      SPASM_KLEN_MUL_MAT_ID_Q3_K_WMMA32,      "mul_mat_id_q3_k_wmma32");
    bctx->k_mul_mat_id_q6_k_wmma32      = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_WMMA32,      SPASM_KLEN_MUL_MAT_ID_Q6_K_WMMA32,      "mul_mat_id_q6_k_wmma32");
    bctx->k_mul_mat_id_iq4_xs_wmma32    = load_wmma_mm_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_XS_WMMA32,    SPASM_KLEN_MUL_MAT_ID_IQ4_XS_WMMA32,    "mul_mat_id_iq4_xs_wmma32");
    bctx->k_mul_mat_id_q5_k_f32_k512    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_K_F32_K512,    SPASM_KLEN_MUL_MAT_ID_Q5_K_F32_K512,    "mul_mat_id_q5_k_f32_k512");
    bctx->k_mul_mat_id_q6_k_f32_k512    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_F32_K512,    SPASM_KLEN_MUL_MAT_ID_Q6_K_F32_K512,    "mul_mat_id_q6_k_f32_k512");
    bctx->k_mul_mat_id_q8_0_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q8_0_F32,         SPASM_KLEN_MUL_MAT_ID_Q8_0_F32,         "mul_mat_id_q8_0_f32");
    bctx->k_mul_mat_id_q5_0_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_0_F32,         SPASM_KLEN_MUL_MAT_ID_Q5_0_F32,         "mul_mat_id_q5_0_f32");
    bctx->k_mul_mat_id_q8_0_rdna35_w64  = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q8_0_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_Q8_0_RDNA35_W64, "mul_mat_id_q8_0_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_q6_k_rdna35_w64  = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_Q6_K_RDNA35_W64, "mul_mat_id_q6_k_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_iq4_xs_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_XS_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_IQ4_XS_RDNA35_W64, "mul_mat_id_iq4_xs_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_q2_k_rdna35_w64  = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q2_K_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_Q2_K_RDNA35_W64, "mul_mat_id_q2_k_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_q4_k_k512_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_K_K512_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_Q4_K_K512_RDNA35_W64, "mul_mat_id_q4_k_k512_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_q5_k_k512_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_K_K512_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_Q5_K_K512_RDNA35_W64, "mul_mat_id_q5_k_k512_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_q6_k_k512_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_K512_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_Q6_K_K512_RDNA35_W64, "mul_mat_id_q6_k_k512_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_iq4_xs_k512_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_XS_K512_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_IQ4_XS_K512_RDNA35_W64, "mul_mat_id_iq4_xs_k512_rdna35_w64")
        : NULL;
    bctx->k_mul_mat_id_nvfp4_rdna35_w64 = arch_is_rdna35(dctx->arch)
        ? load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_NVFP4_RDNA35_W64, SPASM_KLEN_MUL_MAT_ID_NVFP4_RDNA35_W64, "mul_mat_id_nvfp4_rdna35_w64")
        : NULL;
    bctx->k_rms_norm_mul_rope_f32       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_MUL_ROPE_F32,       SPASM_KLEN_RMS_NORM_MUL_ROPE_F32,       "rms_norm_mul_rope_f32");
    bctx->k_rms_norm_mul_mrope_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_MUL_MROPE_F32,      SPASM_KLEN_RMS_NORM_MUL_MROPE_F32,      "rms_norm_mul_mrope_f32");
    bctx->k_rope_set_rows_f16           = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ROPE_SET_ROWS_F16,           SPASM_KLEN_ROPE_SET_ROWS_F16,           "rope_set_rows_f16");
    bctx->k_rope_set_rows_q8_0          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ROPE_SET_ROWS_Q8_0,          SPASM_KLEN_ROPE_SET_ROWS_Q8_0,          "rope_set_rows_q8_0");
    bctx->k_mrope_set_rows_f16          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MROPE_SET_ROWS_F16,          SPASM_KLEN_MROPE_SET_ROWS_F16,          "mrope_set_rows_f16");
    bctx->k_mrope_set_rows_q8_0         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MROPE_SET_ROWS_Q8_0,         SPASM_KLEN_MROPE_SET_ROWS_Q8_0,         "mrope_set_rows_q8_0");
    bctx->k_fwht_f32                    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FWHT_F32,                    SPASM_KLEN_FWHT_F32,                    "fwht_f32");
    bctx->k_fwht_set_rows_q8_0          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FWHT_SET_ROWS_Q8_0,          SPASM_KLEN_FWHT_SET_ROWS_Q8_0,          "fwht_set_rows_q8_0");

#undef load_embedded_kernel
#undef load_wmma_mm_kernel
#undef load_wmma_r4_kernel

    const bool missing_wmma_mm = bctx->has_wmma_mm && (
        !bctx->k_mul_mat_f16_wmma || !bctx->k_mul_mat_f16_wmma_lg || !bctx->k_mul_mat_bf16_wmma || !bctx->k_mul_mat_bf16_wmma_lg ||
        !bctx->k_mul_mat_q8_0_wmma || !bctx->k_mul_mat_q8_0_wmma_lg || !bctx->k_mul_mat_q8_0_wmma_128x64 || !bctx->k_mul_mat_q8_0_wmma_64x128 ||
        !bctx->k_mul_mat_q4_0_wmma || !bctx->k_mul_mat_q4_0_wmma_lg || !bctx->k_mul_mat_q4_0_wmma_128x64 || !bctx->k_mul_mat_q4_0_wmma_64x128 ||
        !bctx->k_mul_mat_q4_1_wmma || !bctx->k_mul_mat_q4_1_wmma_lg || !bctx->k_mul_mat_q4_1_wmma_128x64 || !bctx->k_mul_mat_q4_1_wmma_64x128 ||
        !bctx->k_mul_mat_q4_k_wmma || !bctx->k_mul_mat_q4_k_wmma_lg || !bctx->k_mul_mat_q4_k_wmma_128x64 || !bctx->k_mul_mat_q4_k_wmma_64x128 ||
        !bctx->k_mul_mat_q6_k_wmma || !bctx->k_mul_mat_q6_k_wmma_lg || !bctx->k_mul_mat_q6_k_wmma_128x64 || !bctx->k_mul_mat_q6_k_wmma_64x128 ||
        !bctx->k_mul_mat_q5_0_wmma || !bctx->k_mul_mat_q5_0_wmma_lg ||
        !bctx->k_mul_mat_iq4_nl_wmma || !bctx->k_mul_mat_iq4_nl_wmma_lg ||
        !bctx->k_mul_mat_mxfp4_wmma || !bctx->k_mul_mat_mxfp4_wmma_lg ||
        !bctx->k_mul_mat_nvfp4_wmma || !bctx->k_mul_mat_nvfp4_wmma_lg ||
        !bctx->k_mul_mat_q5_k_wmma || !bctx->k_mul_mat_q5_k_wmma_lg ||
        !bctx->k_mul_mat_q2_k_wmma || !bctx->k_mul_mat_q2_k_wmma_lg ||
        !bctx->k_mul_mat_q3_k_wmma || !bctx->k_mul_mat_q3_k_wmma_lg ||
        !bctx->k_mul_mat_iq4_xs_wmma || !bctx->k_mul_mat_iq4_xs_wmma_lg || !bctx->k_mul_mat_iq4_xs_wmma_128x64 || !bctx->k_mul_mat_iq4_xs_wmma_64x128 ||
        !bctx->k_mul_mat_id_q8_0_wmma32 || !bctx->k_mul_mat_id_q4_0_wmma32 ||
        !bctx->k_mul_mat_id_q5_0_wmma32 || !bctx->k_mul_mat_id_iq4_nl_wmma32 ||
        !bctx->k_mul_mat_id_mxfp4_wmma32 || !bctx->k_mul_mat_id_mxfp4_wmma64 || !bctx->k_mul_mat_id_nvfp4_wmma32 || !bctx->k_mul_mat_id_nvfp4_wmma64 ||
        !bctx->k_mul_mat_id_q4_k_wmma32 || !bctx->k_mul_mat_id_q5_k_wmma32 ||
        !bctx->k_mul_mat_id_q2_k_wmma32 || !bctx->k_mul_mat_id_q3_k_wmma32 ||
        !bctx->k_mul_mat_id_q6_k_wmma32 || !bctx->k_mul_mat_id_iq4_xs_wmma32
    );
    const bool missing_wmma_r4 = bctx->has_wmma_rdna4 && (
        !bctx->k_mul_mat_q4_k_q8_1_mc || !bctx->k_mul_mat_q5_k_q8_1_mc || !bctx->k_mul_mat_iq4_xs_q8_1_mc ||
        !bctx->k_flash_attn_f16_wmma_128 || !bctx->k_flash_attn_f16_wmma_256 || !bctx->k_flash_attn_f16_wmma_512 || !bctx->k_flash_attn_f16_wmma_576 ||
        !bctx->k_flash_attn_q8_0_wmma_128 || !bctx->k_flash_attn_q8_0_wmma_256 || !bctx->k_flash_attn_q8_0_wmma_512 ||
        !bctx->k_flash_attn_gqa_wmma_256 || !bctx->k_flash_attn_gqa_wmma_512 ||
        !bctx->k_lightning_indexer_wmma
    );

    const bool missing_wmma_r35 = arch_is_rdna35(dctx->arch) && (
        !bctx->k_flash_attn_rdna35_wmma_128 || !bctx->k_flash_attn_rdna35_wmma_256 || !bctx->k_flash_attn_rdna35_wmma_512 ||
        !bctx->k_flash_attn_rdna35_sparse_wmma_256 || !bctx->k_flash_attn_rdna35_sparse_wmma_512 ||
        !bctx->k_flash_attn_f16_rdna35_vec || !bctx->k_flash_attn_f16_rdna35_gqa4_vec ||
        !bctx->k_flash_attn_f16_rdna35_gqa_wmma_256 || !bctx->k_flash_attn_rdna35_gqa_wmma_128 ||
        !bctx->k_flash_attn_f16_rdna35_gqa8_vec || !bctx->k_flash_attn_q8_0_rdna35_gqa8_vec ||
        !bctx->k_flash_attn_f16_rdna35_gqa6_vec || !bctx->k_flash_attn_q8_0_rdna35_gqa6_vec ||
        !bctx->k_flash_attn_f16_rdna35_gqa3_vec || !bctx->k_flash_attn_q8_0_rdna35_gqa3_vec ||
        !bctx->k_flash_attn_f16_rdna35_gqa2_vec ||
        !bctx->k_mul_mat_id_q4_k_q8_1_grp8_rdna35_w64 || !bctx->k_mul_mat_id_q5_k_q8_1_grp8_rdna35_w64 || !bctx->k_mul_mat_id_q5_k_k512_grp8_rdna35_w64 || !bctx->k_mul_mat_q4_k_rdna35_w64 || !bctx->k_mul_mat_q4_k_q8_1_rdna35_w64 || !bctx->k_mul_mat_q4_k_q8_1_mc_rdna35 || !bctx->k_mul_mat_q5_k_rdna35_w64 || !bctx->k_mul_mat_q6_k_rdna35_w64 ||
        !bctx->k_mul_mat_q8_0_rdna35_w64 || !bctx->k_mul_mat_q8_0_q8_1_rdna35_w64 || !bctx->k_mul_mat_q8_0_q8_1_smallk_rdna35_w64 || !bctx->k_mul_mat_iq4_xs_rdna35_w64 || !bctx->k_mul_mat_q2_k_rdna35_w64 || !bctx->k_mul_mat_f16_rdna35_w64 ||
        !bctx->k_mul_mat_f32_rdna35_w64 || !bctx->k_mul_mat_bf16_rdna35_w64 || !bctx->k_mul_mat_bf16_wmma_16x16_rdna35 || !bctx->k_mul_mat_q3_k_rdna35_w64 || !bctx->k_mul_mat_iq4_nl_rdna35_w64 || !bctx->k_mul_mat_q5_0_rdna35_w64 ||
        !bctx->k_mul_mat_id_q8_0_rdna35_w64 || !bctx->k_mul_mat_id_q6_k_rdna35_w64 ||
        !bctx->k_mul_mat_id_iq4_xs_rdna35_w64 || !bctx->k_mul_mat_id_q2_k_rdna35_w64 ||
        !bctx->k_mul_mat_id_q4_k_k512_rdna35_w64 || !bctx->k_mul_mat_id_q5_k_k512_rdna35_w64 ||
        !bctx->k_mul_mat_id_q6_k_k512_rdna35_w64 || !bctx->k_mul_mat_id_iq4_xs_k512_rdna35_w64 || !bctx->k_mul_mat_id_nvfp4_rdna35_w64 ||
        !bctx->k_cpy_f32_transpose2d_rdna35_w64 ||
        !bctx->k_lightning_indexer_rdna35_wmma || !bctx->k_lightning_indexer_rdna35_vec ||
        !bctx->k_rms_norm_mul_q8_1_rdna35_w64 || !bctx->k_dsv4_hc_pre_q8_1_rdna35_w64 || !bctx->k_add_rms_norm_mul_q8_1_rdna35_w64 || !bctx->k_rms_norm_mul_add_rms_norm_mul_q8_1_rdna35_w64 || !bctx->k_glu_q8_1_rdna35_w64
    );

    if (missing_wmma_mm || missing_wmma_r4 || missing_wmma_r35 ||
        !bctx->k_quantize_q8_1 || !bctx->k_mul_mat_f32 || !bctx->k_mul_mat_f32_vec4 || !bctx->k_mul_mat_f32_sk || !bctx->k_mul_mat_f32_tile || !bctx->k_mul_mat_f32_small_k || !bctx->k_mul_mat_f16 || !bctx->k_mul_mat_f16_vec || !bctx->k_mul_mat_f16_vec4 || !bctx->k_mul_mat_f16_vec1 || !bctx->k_mul_mat_f16_k4_m1 ||
        !bctx->k_mul_mat_q8_0 || !bctx->k_mul_mat_q8_0_vec || !bctx->k_mul_mat_q8_0_vec4 || !bctx->k_mul_mat_q8_0_q8_1 ||
        !bctx->k_mul_mat_q4_0 || !bctx->k_mul_mat_q4_0_vec4 || !bctx->k_mul_mat_q4_0_vec8 || !bctx->k_mul_mat_q4_0_q8_1_v1 || !bctx->k_mul_mat_q4_0_q8_1 ||
        !bctx->k_mul_mat_q4_k_vec || !bctx->k_mul_mat_q4_k_vec2 || !bctx->k_mul_mat_q4_k_q8_1_v1 || !bctx->k_mul_mat_q4_k_q8_1 ||
        !bctx->k_mul_mat_q6_k_vec || !bctx->k_mul_mat_q6_k_vec2 || !bctx->k_mul_mat_q6_k_q8_1_v1 || !bctx->k_mul_mat_q6_k_q8_1 ||
        !bctx->k_add_f32 || !bctx->k_add_n_f32 || !bctx->k_weighted_sum_f32 || !bctx->k_unary_mul_f32 || !bctx->k_gdn_gate_f32 || !bctx->k_topk_moe_f32 || !bctx->k_concat_f32 || !bctx->k_concat_f32_flat || !bctx->k_cpy_f32_transpose2d || !bctx->k_mul_f32 ||
        !bctx->k_scale_f32 || !bctx->k_scale_silu_q8_1 || !bctx->k_silu_f32 || !bctx->k_sigmoid_f32 || !bctx->k_softplus_f32 ||
        !bctx->k_cpy_f32_f32 || !bctx->k_cpy_f32_vec || !bctx->k_transpose_f32 || !bctx->k_cpy_f32_f16 || !bctx->k_cpy_f16_f32 ||
        !bctx->k_cpy_f32_q8_0 || !bctx->k_cpy_q8_0_f32 || !bctx->k_cpy_q8_0_f16 || !bctx->k_cpy_q8_0_q8_0 ||
        !bctx->k_cpy_b16_b16 || !bctx->k_cpy_b8_b8 || !bctx->k_cpy_f32_bf16 || !bctx->k_cpy_bf16_f32 ||
        !bctx->k_cpy_f16_bf16 || !bctx->k_cpy_bf16_f16 || !bctx->k_cpy_f32_i32 ||
        !bctx->k_cpy_f32_q4_0 || !bctx->k_cpy_f32_q4_1 || !bctx->k_cpy_f32_q5_0 || !bctx->k_cpy_f32_q5_1 ||
        !bctx->k_cpy_q4_0_f32 || !bctx->k_cpy_q4_1_f32 || !bctx->k_cpy_q5_0_f32 || !bctx->k_cpy_q5_1_f32 ||
        !bctx->k_rms_norm_f32 || !bctx->k_rms_norm_f32_w32 || !bctx->k_rms_norm_mul_f32 || !bctx->k_add_rms_norm_mul_f32 || !bctx->k_l2_norm_f32 || !bctx->k_l2_norm_clip_f32 || !bctx->k_inkling_conv_f32 || !bctx->k_inkling_ctrl_f32 || !bctx->k_situ_f32 || !bctx->k_norm_f32 || !bctx->k_unary_ext || !bctx->k_glu_ext || !bctx->k_soft_max_f32 || !bctx->k_soft_max_f32_wg256 ||
        !bctx->k_get_rows_f32 || !bctx->k_get_rows_f32_vec || !bctx->k_get_rows_f16 || !bctx->k_get_rows_q8_0 ||
        !bctx->k_get_rows_q4_0 || !bctx->k_get_rows_q4_k || !bctx->k_get_rows_q6_k ||
        !bctx->k_set_rows_f32_f16 || !bctx->k_set_rows_f32_bf16 || !bctx->k_set_rows_f32_f32 || !bctx->k_set_rows_f32_q8_0 || !bctx->k_set_rows_f32_q4_0 ||
        !bctx->k_set_rows_f32_q4_1 || !bctx->k_set_rows_f32_q5_0 || !bctx->k_set_rows_f32_q5_1 ||
        !bctx->k_swiglu_f32 || !bctx->k_fill_f32 || !bctx->k_fill_f16 || !bctx->k_rope_f32 ||
        !bctx->k_mrope_f32 || !bctx->k_ssm_conv_f32 || !bctx->k_ssm_conv_f32_tiled || !bctx->k_gdn_128_f32 || !bctx->k_gdn_128_prefill_f32 || !bctx->k_gdn_gen_f32 ||
        !bctx->k_flash_attn_f16_vec ||
        !bctx->k_flash_attn_q8_0_vec ||
        !bctx->k_flash_attn_gen_vec || !bctx->k_flash_attn_large_d ||
        !bctx->k_flash_attn_split_reduce || !bctx->k_fa_sparse_compact || !bctx->k_fa_top_k_to_idx ||
        !bctx->k_sub_f32 || !bctx->k_div_f32 || !bctx->k_binop_4d || !bctx->k_sqrt_f32 || !bctx->k_clamp_f32 ||
        !bctx->k_repeat_f32 || !bctx->k_repeat_b16 || !bctx->k_sum_rows_f32 || !bctx->k_add_id_f32 ||
        !bctx->k_argsort_f32 || !bctx->k_argsort_bitonic_local4096 || !bctx->k_argsort_bitonic_step ||
        !bctx->k_arange_f32 || !bctx->k_top_k_stage1 || !bctx->k_top_k_stage2 || !bctx->k_top_k_radix_f32 ||
        !bctx->k_top_k_mwg_hist || !bctx->k_top_k_mwg_scan || !bctx->k_top_k_mwg_filter || !bctx->k_top_k_mwg_finish ||
        !bctx->k_sum_all || !bctx->k_argmax_f32 || !bctx->k_count_equal_i32 || !bctx->k_top_k_mask ||
        !bctx->k_diag || !bctx->k_roll_f32 || !bctx->k_out_prod || !bctx->k_ssm_scan_f32 ||
        !bctx->k_tri || !bctx->k_cumsum_f32 || !bctx->k_solve_tri_f32 || !bctx->k_gdn_ext_f32 || !bctx->k_gdn_128_ext_f32 ||
        !bctx->k_rwkv_wkv6_f32 || !bctx->k_gla_f32 || !bctx->k_rwkv_wkv7_f32 ||
        !bctx->k_dsv4_hc_comb_f32 || !bctx->k_dsv4_hc_pre_f32 || !bctx->k_dsv4_hc_post_f32 || !bctx->k_lightning_indexer ||
        !bctx->k_im2col || !bctx->k_im2col_1d_flat || !bctx->k_col2im_1d || !bctx->k_conv_nd || !bctx->k_conv_2d_dw || !bctx->k_conv_transpose_nd ||
        !bctx->k_pool_nd || !bctx->k_group_norm_f32 || !bctx->k_upscale_f32 || !bctx->k_pad_reflect_1d_f32 || !bctx->k_timestep_embedding_f32 || !bctx->k_rope_ext ||
        !bctx->k_get_rows_back || !bctx->k_repeat_back_f32 || !bctx->k_silu_back || !bctx->k_rms_norm_back_f32 || !bctx->k_soft_max_back_f32 ||
        !bctx->k_ce_loss_row_f32 || !bctx->k_ce_loss_back_f32 || !bctx->k_opt_step_adamw_f32 || !bctx->k_opt_step_sgd_f32 ||
        !bctx->k_mul_mat_id_f32 || !bctx->k_mul_mat_id_f16 || !bctx->k_mul_mat_id_f16_vec ||
        !bctx->k_mul_mat_id_q8_0 || !bctx->k_mul_mat_id_q8_0_vec4 ||
        !bctx->k_mul_mat_id_q4_0 || !bctx->k_mul_mat_id_q4_0_vec8 || !bctx->k_mul_mat_id_q4_0_q8_1 ||
        !bctx->k_mul_mat_id_q4_k_vec || !bctx->k_mul_mat_id_q4_k_q8_1 ||
        !bctx->k_mul_mat_id_q6_k_vec || !bctx->k_mul_mat_id_q6_k_q8_1 ||
        !bctx->k_get_rows_bf16 || !bctx->k_get_rows_q5_k || !bctx->k_get_rows_q3_k || !bctx->k_get_rows_q2_k || !bctx->k_get_rows_iq4_xs || !bctx->k_get_rows_mxfp4 ||
        !bctx->k_mul_mat_bf16 || !bctx->k_mul_mat_bf16_vec || !bctx->k_mul_mat_bf16_vec4 ||
        !bctx->k_mul_mat_q5_k_q8_1 || !bctx->k_mul_mat_q5_k_q8_1_v8 || !bctx->k_mul_mat_q3_k_q8_1 || !bctx->k_mul_mat_q2_k_q8_1 || !bctx->k_mul_mat_iq4_xs_q8_1 || !bctx->k_mul_mat_iq4_xs_q8_1_v8 || !bctx->k_mul_mat_mxfp4_q8_1 ||
        !bctx->k_mul_mat_id_bf16 || !bctx->k_mul_mat_id_bf16_vec ||
        !bctx->k_mul_mat_id_q5_k_q8_1 || !bctx->k_mul_mat_id_q3_k_q8_1 || !bctx->k_mul_mat_id_q2_k_q8_1 || !bctx->k_mul_mat_id_q5_k_q8_1_k512 || !bctx->k_mul_mat_id_q6_k_q8_1_k512 || !bctx->k_mul_mat_id_iq4_xs_q8_1 || !bctx->k_mul_mat_id_mxfp4_q8_1 ||
        !bctx->k_tanh_f32 || !bctx->k_gelu_f32 || !bctx->k_log_f32 || !bctx->k_cpy_i32_f32 ||
        !bctx->k_geglu_f32 || !bctx->k_swiglu_oai_f32 || !bctx->k_pad_f32 || !bctx->k_mul_mat_id_scale_f32 || !bctx->k_flash_attn_q8_0_vec_512 || !bctx->k_flash_attn_gqa8_vec_64 || !bctx->k_flash_attn_gqa8_vec_128 || !bctx->k_flash_attn_gqa8_vec || !bctx->k_flash_attn_gqa8_vec_512 ||
        !bctx->k_get_rows_q4_1 || !bctx->k_get_rows_q5_0 || !bctx->k_get_rows_q5_1 || !bctx->k_get_rows_iq4_nl || !bctx->k_get_rows_nvfp4 ||
        !bctx->k_get_rows_q1_0 || !bctx->k_get_rows_q2_0 || !bctx->k_get_rows_tq1_0 || !bctx->k_get_rows_tq2_0 ||
        !bctx->k_get_rows_iq2_xxs || !bctx->k_get_rows_iq2_xs || !bctx->k_get_rows_iq2_s ||
        !bctx->k_get_rows_iq3_xxs || !bctx->k_get_rows_iq3_s || !bctx->k_get_rows_iq1_s || !bctx->k_get_rows_iq1_m ||
        !bctx->k_mul_mat_q4_1_q8_1 || !bctx->k_mul_mat_q5_0_q8_1 || !bctx->k_mul_mat_q5_1_q8_1 || !bctx->k_mul_mat_iq4_nl_q8_1 || !bctx->k_mul_mat_nvfp4_q8_1 ||
        !bctx->k_mul_mat_q1_0_q8_1 || !bctx->k_mul_mat_q2_0_q8_1 || !bctx->k_mul_mat_tq1_0_q8_1 || !bctx->k_mul_mat_tq2_0_q8_1 ||
        !bctx->k_mul_mat_iq2_xxs_q8_1 || !bctx->k_mul_mat_iq2_xs_q8_1 || !bctx->k_mul_mat_iq2_s_q8_1 ||
        !bctx->k_mul_mat_iq3_xxs_q8_1 || !bctx->k_mul_mat_iq3_s_q8_1 || !bctx->k_mul_mat_iq1_s_q8_1 || !bctx->k_mul_mat_iq1_m_q8_1 ||
        !bctx->k_mul_mat_id_q4_1_q8_1 || !bctx->k_mul_mat_id_q5_0_q8_1 || !bctx->k_mul_mat_id_q5_1_q8_1 || !bctx->k_mul_mat_id_iq4_nl_q8_1 || !bctx->k_mul_mat_id_nvfp4_q8_1 ||
        !bctx->k_mul_mat_id_q1_0_q8_1 || !bctx->k_mul_mat_id_q2_0_q8_1 || !bctx->k_mul_mat_id_tq1_0_q8_1 || !bctx->k_mul_mat_id_tq2_0_q8_1 ||
        !bctx->k_mul_mat_id_iq2_xxs_q8_1 || !bctx->k_mul_mat_id_iq2_xs_q8_1 || !bctx->k_mul_mat_id_iq2_s_q8_1 ||
        !bctx->k_mul_mat_id_iq3_xxs_q8_1 || !bctx->k_mul_mat_id_iq3_s_q8_1 || !bctx->k_mul_mat_id_iq1_s_q8_1 || !bctx->k_mul_mat_id_iq1_m_q8_1 ||
        !bctx->k_moe_group_ids || !bctx->k_mul_mat_id_mxfp4_q8_1_grp8 || !bctx->k_mul_mat_id_iq4_xs_q8_1_grp8 ||
        !bctx->k_mul_mat_id_q4_k_q8_1_grp8 || !bctx->k_mul_mat_id_q6_k_q8_1_grp8 || !bctx->k_mul_mat_id_q5_k_q8_1_grp8 ||
        !bctx->k_mul_mat_id_q2_k_q8_1_grp8 || !bctx->k_mul_mat_id_q3_k_q8_1_grp8 ||
        !bctx->k_mul_mat_id_nvfp4_q8_1_grp8 || !bctx->k_mul_mat_id_q8_0_q8_1_grp8 || !bctx->k_mul_mat_id_q5_0_q8_1_grp8 ||
        !bctx->k_mul_mat_id_q4_0_q8_1_grp8 || !bctx->k_mul_mat_id_iq4_nl_q8_1_grp8 ||
        !bctx->k_moe_group_ids_32 || !bctx->k_moe_group_ids_64 ||
        !bctx->k_mul_mat_id_q5_k_f32_k512 || !bctx->k_mul_mat_id_q6_k_f32_k512 ||
        !bctx->k_mul_mat_id_q8_0_f32 || !bctx->k_mul_mat_id_q5_0_f32 ||
        !bctx->k_rms_norm_mul_rope_f32 || !bctx->k_rms_norm_mul_mrope_f32 ||
        !bctx->k_rope_set_rows_f16 || !bctx->k_rope_set_rows_q8_0 ||
        !bctx->k_mrope_set_rows_f16 || !bctx->k_mrope_set_rows_q8_0 ||
        !bctx->k_fwht_f32 || !bctx->k_fwht_set_rows_q8_0) {
        ggml_backend_t tmp = (ggml_backend_t)calloc(1, sizeof(*tmp));
        if (tmp) {
            tmp->context = bctx;
            spasm_backend_free(tmp);
        }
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

static bool spasm_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16 && src1->type != GGML_TYPE_BF16) ||
                op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src0->type != GGML_TYPE_F32 &&
                src0->type != GGML_TYPE_F16 &&
                src0->type != GGML_TYPE_BF16 &&
                src0->type != GGML_TYPE_Q8_0 &&
                src0->type != GGML_TYPE_Q4_0 &&
                src0->type != GGML_TYPE_Q4_1 &&
                src0->type != GGML_TYPE_Q5_0 &&
                src0->type != GGML_TYPE_Q5_1 &&
                src0->type != GGML_TYPE_Q4_K &&
                src0->type != GGML_TYPE_Q5_K &&
                src0->type != GGML_TYPE_Q6_K &&
                src0->type != GGML_TYPE_Q3_K &&
                src0->type != GGML_TYPE_Q2_K &&
                src0->type != GGML_TYPE_IQ4_NL &&
                src0->type != GGML_TYPE_IQ4_XS &&
                src0->type != GGML_TYPE_MXFP4 &&
                src0->type != GGML_TYPE_NVFP4 &&
                src0->type != GGML_TYPE_Q1_0 &&
                src0->type != GGML_TYPE_Q2_0 &&
                src0->type != GGML_TYPE_TQ1_0 &&
                src0->type != GGML_TYPE_TQ2_0 &&
                src0->type != GGML_TYPE_IQ2_XXS &&
                src0->type != GGML_TYPE_IQ2_XS &&
                src0->type != GGML_TYPE_IQ2_S &&
                src0->type != GGML_TYPE_IQ3_XXS &&
                src0->type != GGML_TYPE_IQ3_S &&
                src0->type != GGML_TYPE_IQ1_S &&
                src0->type != GGML_TYPE_IQ1_M) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 ||
                 src0->type == GGML_TYPE_Q4_1 || src0->type == GGML_TYPE_Q5_0 ||
                 src0->type == GGML_TYPE_Q5_1 || src0->type == GGML_TYPE_IQ4_NL ||
                 src0->type == GGML_TYPE_MXFP4) &&
                (src0->ne[0] == 0 || (src0->ne[0] % 32) != 0)) {
                return false;
            }
            if ((src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_Q2_0) &&
                (src0->ne[0] == 0 || (src0->ne[0] % 64) != 0)) {
                return false;
            }
            if (src0->type == GGML_TYPE_Q1_0 && (src0->ne[0] == 0 || (src0->ne[0] % 128) != 0)) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
                 src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q3_K ||
                 src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_IQ4_XS ||
                 src0->type == GGML_TYPE_TQ1_0 || src0->type == GGML_TYPE_TQ2_0 ||
                 src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                 src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS ||
                 src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ1_S ||
                 src0->type == GGML_TYPE_IQ1_M) &&
                (src0->ne[0] == 0 || (src0->ne[0] % 256) != 0)) {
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
            if (src0->type == GGML_TYPE_Q4_1 || src0->type == GGML_TYPE_Q5_0 ||
                src0->type == GGML_TYPE_Q5_1 || src0->type == GGML_TYPE_Q5_K ||
                src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q2_K ||
                src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_IQ4_XS ||
                src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4 ||
                src0->type == GGML_TYPE_Q1_0 || src0->type == GGML_TYPE_Q2_0 ||
                src0->type == GGML_TYPE_TQ1_0 || src0->type == GGML_TYPE_TQ2_0 ||
                src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS ||
                src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ1_S ||
                src0->type == GGML_TYPE_IQ1_M) {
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

        case GGML_OP_MUL_MAT_ID: {
            const struct ggml_tensor * as  = op->src[0];
            const struct ggml_tensor * b   = op->src[1];
            const struct ggml_tensor * ids = op->src[2];
            if ((b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_F16 && b->type != GGML_TYPE_BF16) ||
                op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
                return false;
            }
            if (as->type != GGML_TYPE_F32 &&
                as->type != GGML_TYPE_F16 &&
                as->type != GGML_TYPE_BF16 &&
                as->type != GGML_TYPE_Q8_0 &&
                as->type != GGML_TYPE_Q4_0 &&
                as->type != GGML_TYPE_Q4_1 &&
                as->type != GGML_TYPE_Q5_0 &&
                as->type != GGML_TYPE_Q5_1 &&
                as->type != GGML_TYPE_Q4_K &&
                as->type != GGML_TYPE_Q5_K &&
                as->type != GGML_TYPE_Q6_K &&
                as->type != GGML_TYPE_Q3_K &&
                as->type != GGML_TYPE_Q2_K &&
                as->type != GGML_TYPE_IQ4_NL &&
                as->type != GGML_TYPE_IQ4_XS &&
                as->type != GGML_TYPE_MXFP4 &&
                as->type != GGML_TYPE_NVFP4 &&
                as->type != GGML_TYPE_Q1_0 &&
                as->type != GGML_TYPE_Q2_0 &&
                as->type != GGML_TYPE_TQ1_0 &&
                as->type != GGML_TYPE_TQ2_0 &&
                as->type != GGML_TYPE_IQ2_XXS &&
                as->type != GGML_TYPE_IQ2_XS &&
                as->type != GGML_TYPE_IQ2_S &&
                as->type != GGML_TYPE_IQ3_XXS &&
                as->type != GGML_TYPE_IQ3_S &&
                as->type != GGML_TYPE_IQ1_S &&
                as->type != GGML_TYPE_IQ1_M) {
                return false;
            }
            if ((as->type == GGML_TYPE_Q8_0 || as->type == GGML_TYPE_Q4_0 ||
                 as->type == GGML_TYPE_Q4_1 || as->type == GGML_TYPE_Q5_0 ||
                 as->type == GGML_TYPE_Q5_1 || as->type == GGML_TYPE_IQ4_NL ||
                 as->type == GGML_TYPE_MXFP4) &&
                (as->ne[0] == 0 || (as->ne[0] % 32) != 0)) {
                return false;
            }
            if ((as->type == GGML_TYPE_NVFP4 || as->type == GGML_TYPE_Q2_0) &&
                (as->ne[0] == 0 || (as->ne[0] % 64) != 0)) {
                return false;
            }
            if (as->type == GGML_TYPE_Q1_0 && (as->ne[0] == 0 || (as->ne[0] % 128) != 0)) {
                return false;
            }
            if ((as->type == GGML_TYPE_Q4_K || as->type == GGML_TYPE_Q5_K ||
                 as->type == GGML_TYPE_Q6_K || as->type == GGML_TYPE_Q3_K ||
                 as->type == GGML_TYPE_Q2_K || as->type == GGML_TYPE_IQ4_XS ||
                 as->type == GGML_TYPE_TQ1_0 || as->type == GGML_TYPE_TQ2_0 ||
                 as->type == GGML_TYPE_IQ2_XXS || as->type == GGML_TYPE_IQ2_XS ||
                 as->type == GGML_TYPE_IQ2_S || as->type == GGML_TYPE_IQ3_XXS ||
                 as->type == GGML_TYPE_IQ3_S || as->type == GGML_TYPE_IQ1_S ||
                 as->type == GGML_TYPE_IQ1_M) &&
                (as->ne[0] == 0 || (as->ne[0] % 256) != 0)) {
                return false;
            }
            if ((as->type == GGML_TYPE_Q4_1 || as->type == GGML_TYPE_Q5_0 ||
                 as->type == GGML_TYPE_Q5_1 || as->type == GGML_TYPE_Q5_K ||
                 as->type == GGML_TYPE_Q3_K || as->type == GGML_TYPE_Q2_K ||
                 as->type == GGML_TYPE_IQ4_NL || as->type == GGML_TYPE_IQ4_XS ||
                 as->type == GGML_TYPE_MXFP4 || as->type == GGML_TYPE_NVFP4 ||
                 as->type == GGML_TYPE_Q1_0 || as->type == GGML_TYPE_Q2_0 ||
                 as->type == GGML_TYPE_TQ1_0 || as->type == GGML_TYPE_TQ2_0 ||
                 as->type == GGML_TYPE_IQ2_XXS || as->type == GGML_TYPE_IQ2_XS ||
                 as->type == GGML_TYPE_IQ2_S || as->type == GGML_TYPE_IQ3_XXS ||
                 as->type == GGML_TYPE_IQ3_S || as->type == GGML_TYPE_IQ1_S ||
                 as->type == GGML_TYPE_IQ1_M) &&
                ids->ne[1] > 65535) {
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

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const int t0 = binop_type_id(src0->type);
            const int t1 = binop_type_id(src1->type);
            const int td = binop_type_id(op->type);
            if (t0 < 0 || t1 < 0 || td < 0) {
                return false;
            }
            if ((t0 == 3 || t1 == 3 || td == 3) && !(t0 == 3 && t1 == 3 && td == 3)) {
                return false;
            }
            if (!ggml_are_same_shape(src0, op)) {
                return false;
            }
            if (src1->ne[0] <= 0 || src1->ne[1] <= 0 || src1->ne[2] <= 0 || src1->ne[3] <= 0 ||
                (op->ne[0] % src1->ne[0]) != 0 ||
                (op->ne[1] % src1->ne[1]) != 0 ||
                (op->ne[2] % src1->ne[2]) != 0 ||
                (op->ne[3] % src1->ne[3]) != 0) {
                return false;
            }
            if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                (src1->ne[0] == op->ne[0] || src1->ne[0] == 1)) {
                return op->ne[0] <= (int64_t)UINT32_MAX &&
                       src0->nb[0] <= (size_t)UINT32_MAX &&
                       src1->nb[0] <= (size_t)UINT32_MAX &&
                       op->nb[0]   <= (size_t)UINT32_MAX;
            }
            return ggml_nelements(op) <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX && src0->nb[1] <= (size_t)UINT32_MAX &&
                   src0->nb[2] <= (size_t)UINT32_MAX && src0->nb[3] <= (size_t)UINT32_MAX &&
                   src1->nb[0] <= (size_t)UINT32_MAX && src1->nb[1] <= (size_t)UINT32_MAX &&
                   src1->nb[2] <= (size_t)UINT32_MAX && src1->nb[3] <= (size_t)UINT32_MAX &&
                   op->nb[0]   <= (size_t)UINT32_MAX && op->nb[1]   <= (size_t)UINT32_MAX &&
                   op->nb[2]   <= (size_t)UINT32_MAX && op->nb[3]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_ADD_ID: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const struct ggml_tensor * ids  = op->src[2];
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
                ids->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) ||
                ids->nb[0] != sizeof(int32_t) || op->nb[0] != sizeof(float)) {
                return false;
            }
            if (!ggml_are_same_shape(src0, op) ||
                src1->ne[0] != op->ne[0] ||
                ids->ne[0] != op->ne[1] ||
                ids->ne[1] != op->ne[2] ||
                op->ne[1] > 65535) {
                return false;
            }
            return op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
                   src1->nb[1] <= (size_t)UINT32_MAX &&
                   ids->nb[1]  <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX && op->nb[2] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_CLAMP: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(src0, op) &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_PAD: {
            const struct ggml_tensor * src0 = op->src[0];
            const int32_t * ip = (const int32_t *)op->op_params;
            if (ip[8] != 0) {
                return false; /* circular pad not supported */
            }
            if (ip[0] < 0 || ip[1] < 0 || ip[2] < 0 || ip[3] < 0 ||
                ip[4] < 0 || ip[5] < 0 || ip[6] < 0 || ip[7] < 0) {
                return false;
            }
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float) &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   op->ne[1] <= 65535 &&
                   op->ne[2] <= 65535 &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   src0->nb[2] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX &&
                   op->nb[2]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_REPEAT: {
            const struct ggml_tensor * src0 = op->src[0];
            if (src0->type != op->type) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_I32 &&
                op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_BF16 &&
                op->type != GGML_TYPE_I16) {
                return false;
            }
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                if (src0->ne[d] <= 0 || (op->ne[d] % src0->ne[d]) != 0) {
                    return false;
                }
            }
            return op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->ne[1] <= (int64_t)UINT32_MAX &&
                   src0->ne[2] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   op->ne[0] == 1 &&
                   op->ne[1] == src0->ne[1] &&
                   op->ne[2] == src0->ne[2] &&
                   op->ne[3] == src0->ne[3] &&
                   op->nb[0] == sizeof(float) &&
                   src0->ne[0] > 0 &&
                   src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->ne[1] <= (int64_t)(UINT32_MAX / 32u) &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SUM: {
            const struct ggml_tensor * src0 = op->src[0];
            return unary_dtype_code(src0->type) >= 0 &&
                   op->type == src0->type &&
                   ggml_is_scalar(op) &&
                   ggml_nelements(src0) <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   src0->nb[2] <= (size_t)UINT32_MAX &&
                   src0->nb[3] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_ARGMAX: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_I32 &&
                   src0->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(int32_t) &&
                   src0->ne[0] > 0 &&
                   src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->ne[1] <= (int64_t)(UINT32_MAX / 256u) &&
                   src0->ne[2] == 1 &&
                   src0->ne[3] == 1 &&
                   src0->nb[1] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_COUNT_EQUAL: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            return src0->type == GGML_TYPE_I32 &&
                   src1->type == GGML_TYPE_I32 &&
                   op->type == GGML_TYPE_I64 &&
                   ggml_are_same_shape(src0, src1) &&
                   ggml_is_scalar(op) &&
                   ggml_nelements(src0) <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX && src0->nb[1] <= (size_t)UINT32_MAX &&
                   src0->nb[2] <= (size_t)UINT32_MAX && src0->nb[3] <= (size_t)UINT32_MAX &&
                   src1->nb[0] <= (size_t)UINT32_MAX && src1->nb[1] <= (size_t)UINT32_MAX &&
                   src1->nb[2] <= (size_t)UINT32_MAX && src1->nb[3] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_TOP_K_MASK: {
            const struct ggml_tensor * mask   = op->src[0];
            const struct ggml_tensor * top_k  = op->src[1];
            const struct ggml_tensor * score  = op->src[2];
            const struct ggml_tensor * blocks = op->src[3];
            const struct ggml_tensor * extra  = op->src[4];
            if ((op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) ||
                mask->type != op->type ||
                top_k->type != GGML_TYPE_I32 ||
                mask->nb[0] != ggml_type_size(op->type) ||
                op->nb[0] != ggml_type_size(op->type)) {
                return false;
            }
            if ((score && score->type != GGML_TYPE_F32) ||
                (blocks && blocks->type != GGML_TYPE_I32) ||
                (extra && extra->type != GGML_TYPE_I32)) {
                return false;
            }
            if ((mask->ne[1] != 1 && mask->ne[1] != op->ne[1]) ||
                (mask->ne[2] != 1 && mask->ne[2] != op->ne[2]) ||
                (mask->ne[3] != 1 && mask->ne[3] != op->ne[3])) {
                return false;
            }
            return op->ne[1] <= (int64_t)(UINT32_MAX / 256u) &&
                   op->ne[2] <= 65535 &&
                   op->ne[3] <= 65535 &&
                   mask->ne[0] <= (int64_t)UINT32_MAX &&
                   top_k->ne[0] <= (int64_t)UINT32_MAX;
        }

        case GGML_OP_DIAG: {
            const struct ggml_tensor * src0 = op->src[0];
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16) &&
                   src0->type == op->type &&
                   src0->nb[0] == ggml_type_size(op->type) &&
                   op->nb[0]   == ggml_type_size(op->type) &&
                   src0->ne[0] == op->ne[0] &&
                   src0->ne[0] == op->ne[1] &&
                   src0->ne[1] == 1 &&
                   src0->ne[2] == op->ne[2] &&
                   src0->ne[3] == op->ne[3] &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   op->nb[1] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_ROLL: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(src0, op) &&
                   src0->nb[0] == sizeof(float) &&
                   op->nb[0]   == sizeof(float) &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   op->ne[1] <= 65535 &&
                   op->ne[2] <= 65535 &&
                   src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX && op->nb[2]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SET: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_I32 ||
                    op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16) &&
                   src0->type == op->type &&
                   src1->type == op->type &&
                   ggml_are_same_shape(src0, op) &&
                   ggml_is_contiguous(src0) &&
                   ggml_is_contiguous(op) &&
                   src1->nb[0] == ggml_type_size(op->type) &&
                   ggml_nelements(op) <= (int64_t)UINT32_MAX &&
                   src1->ne[0] <= (int64_t)UINT32_MAX;
        }

        case GGML_OP_ACC: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            return src0->type == GGML_TYPE_F32 &&
                   src1->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(src0, op) &&
                   ggml_is_contiguous(src0) &&
                   ggml_is_contiguous(op) &&
                   src1->nb[0] == sizeof(float) &&
                   ggml_nelements(op) <= (int64_t)UINT32_MAX &&
                   ggml_nelements(src1) <= (int64_t)UINT32_MAX;
        }

        case GGML_OP_OUT_PROD: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
                (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
                op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src0->type == GGML_TYPE_F16 && (src0->ne[2] != src1->ne[2] || src0->ne[3] != src1->ne[3])) {
                return false;
            }
            return src0->nb[0] == ggml_type_size(src0->type) &&
                   op->nb[0]   == sizeof(float) &&
                   src0->ne[0] == op->ne[0] &&
                   src1->ne[0] == op->ne[1] &&
                   src0->ne[1] == src1->ne[1] &&
                   src0->ne[2] > 0 && (op->ne[2] % src0->ne[2]) == 0 &&
                   src0->ne[3] > 0 && (op->ne[3] % src0->ne[3]) == 0 &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   op->ne[1] <= (int64_t)UINT32_MAX &&
                   src0->ne[1] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   src1->nb[0] <= (size_t)UINT32_MAX &&
                   src1->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SQR:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LEAKY_RELU: {
            const struct ggml_tensor * src0 = op->src[0];
            const int sdt = unary_dtype_code(src0->type);
            const int ddt = unary_dtype_code(op->type);
            if (sdt < 0 || ddt < 0) {
                return false;
            }
            if (sdt != ddt && op->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_are_same_shape(src0, op)) {
                return false;
            }
            return op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_ARGSORT: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_I32 &&
                   ggml_are_same_shape(src0, op) &&
                   src0->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(int32_t) &&
                   src0->ne[0] >= 1 &&
                   src0->ne[0] <= (1LL << 26) &&
                   src0->ne[1] <= (int64_t)(UINT32_MAX / 256u) &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= (int64_t)(UINT32_MAX - 64u);

        case GGML_OP_TOP_K: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0 != NULL &&
                   src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_I32 &&
                   src0->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(int32_t) &&
                   op->ne[0] >= 1 &&
                   op->ne[0] <= src0->ne[0] &&
                   src0->ne[0] <= (1LL << 26) &&
                   src0->ne[1] == op->ne[1] &&
                   src0->ne[2] == op->ne[2] &&
                   src0->ne[3] == op->ne[3];
        }

        case GGML_OP_SCALE: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(src0, op) &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_UNARY: {
            const struct ggml_tensor * src0 = op->src[0];
            enum ggml_unary_op uop = ggml_get_unary_op(op);
            if (unary_op_to_ext_id(uop) < 0) {
                return false;
            }
            const int sdt = unary_dtype_code(src0->type);
            const int ddt = unary_dtype_code(op->type);
            if (sdt < 0 || ddt < 0) {
                return false;
            }
            if (sdt != ddt && op->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_are_same_shape(src0, op)) {
                return false;
            }
            return op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_CONCAT: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const int32_t dim = ((const int32_t *)op->op_params)[0];
            if (dim < 0 || dim > 3) {
                return false;
            }
            if ((op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_I32) ||
                src0->type != op->type || src1->type != op->type) {
                return false;
            }
            return src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src1->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   src1->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP: {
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

        case GGML_OP_NORM: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(src0, op) &&
                   src0->ne[0] > 0 &&
                   src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->ne[1] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0]   <= (size_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX &&
                   (uint64_t)src0->ne[0] * (uint64_t)src0->nb[0] <= (uint64_t)UINT32_MAX &&
                   (uint64_t)op->ne[0]   * (uint64_t)op->nb[0]   <= (uint64_t)UINT32_MAX;
        }

        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(src0, op) &&
                   src0->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float) &&
                   src0->ne[0] > 0 &&
                   src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SOFT_MAX: {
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

        case GGML_OP_GET_ROWS: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const bool is_i32_rows = (src0->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32);
            const bool is_f32_rows =
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
                 src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_1 ||
                 src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_Q5_1 ||
                 src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
                 src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q2_K ||
                 src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_IQ4_XS ||
                 src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4 ||
                 src0->type == GGML_TYPE_Q1_0 || src0->type == GGML_TYPE_Q2_0 ||
                 src0->type == GGML_TYPE_TQ1_0 || src0->type == GGML_TYPE_TQ2_0 ||
                 src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                 src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS ||
                 src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ1_S ||
                 src0->type == GGML_TYPE_IQ1_M) &&
                op->type == GGML_TYPE_F32;
            if ((!is_i32_rows && !is_f32_rows) || src1->type != GGML_TYPE_I32) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 ||
                 src0->type == GGML_TYPE_Q4_1 || src0->type == GGML_TYPE_Q5_0 ||
                 src0->type == GGML_TYPE_Q5_1 || src0->type == GGML_TYPE_IQ4_NL ||
                 src0->type == GGML_TYPE_MXFP4) &&
                (src0->ne[0] == 0 || (src0->ne[0] % 32) != 0)) {
                return false;
            }
            if ((src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_Q2_0) &&
                (src0->ne[0] == 0 || (src0->ne[0] % 64) != 0)) {
                return false;
            }
            if (src0->type == GGML_TYPE_Q1_0 && (src0->ne[0] == 0 || (src0->ne[0] % 128) != 0)) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
                 src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q3_K ||
                 src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_IQ4_XS ||
                 src0->type == GGML_TYPE_TQ1_0 || src0->type == GGML_TYPE_TQ2_0 ||
                 src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                 src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS ||
                 src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ1_S ||
                 src0->type == GGML_TYPE_IQ1_M) &&
                (src0->ne[0] == 0 || (src0->ne[0] % 256) != 0)) {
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

        case GGML_OP_SET_ROWS: {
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

        case GGML_OP_GLU: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            enum ggml_glu_op gop = ggml_get_glu_op(op);
            if (gop < 0 || gop >= GGML_GLU_OP_COUNT) {
                return false;
            }
            if (unary_dtype_code(src0->type) < 0 || op->type != src0->type) {
                return false;
            }
            if (!ggml_is_contiguous_1(src0) || !ggml_is_contiguous_1(op)) {
                return false;
            }
            if (src1 != NULL) {
                if (src1->type != src0->type || !ggml_is_contiguous_1(src1)) {
                    return false;
                }
            }
            if (src0->type == GGML_TYPE_F32 && gop == GGML_GLU_OP_SWIGLU) {
                return ggml_nelements(op) <= (int64_t)UINT32_MAX;
            }
            return op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX &&
                   (!src1 || src1->nb[1] <= (size_t)UINT32_MAX);
        }

        case GGML_OP_FILL: {
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   op->nb[0] == ggml_type_size(op->type) &&
                   ggml_nelements(op) <= (int64_t)UINT32_MAX;
        }

        case GGML_OP_ROPE_BACK:
        case GGML_OP_ROPE: {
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

        case GGML_OP_SSM_CONV: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
                return false;
            }
            if (src1->ne[0] <= 0 || src0->ne[1] != op->ne[0]) {
                return false;
            }
            return src1->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->ne[1] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   src1->nb[1] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SSM_SCAN: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const struct ggml_tensor * src2 = op->src[2];
            const struct ggml_tensor * src3 = op->src[3];
            const struct ggml_tensor * src4 = op->src[4];
            const struct ggml_tensor * src5 = op->src[5];
            const struct ggml_tensor * src6 = op->src[6];
            const int32_t K = ((const int32_t *)op->op_params)[0];
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   src2->type == GGML_TYPE_F32 && src3->type == GGML_TYPE_F32 &&
                   src4->type == GGML_TYPE_F32 && src5->type == GGML_TYPE_F32 &&
                   src6->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) &&
                   src2->nb[0] == sizeof(float) && src3->nb[0] == sizeof(float) &&
                   src4->nb[0] == sizeof(float) && src5->nb[0] == sizeof(float) &&
                   src6->nb[0] == sizeof(int32_t) &&
                   src0->ne[0] > 0 && src0->ne[0] <= 256 &&
                   src4->ne[1] > 0 && (src1->ne[1] % src4->ne[1]) == 0 &&
                   src1->ne[1] <= 65535 && src1->ne[3] <= 65535 &&
                   K >= 1 &&
                   (src3->ne[0] == 1 || src3->ne[0] == src0->ne[0]) &&
                   src0->nb[3] <= (size_t)UINT32_MAX &&
                   src1->nb[3] <= (size_t)UINT32_MAX &&
                   src4->nb[3] <= (size_t)UINT32_MAX &&
                   src5->nb[3] <= (size_t)UINT32_MAX &&
                   (uint64_t)src0->ne[1] * (uint64_t)src1->ne[1] * (uint64_t)src1->ne[2] * sizeof(float) <= (uint64_t)UINT32_MAX;
        }

        case GGML_OP_TRI: {
            const struct ggml_tensor * src0 = op->src[0];
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16) &&
                   src0->type == op->type &&
                   ggml_are_same_shape(src0, op) &&
                   ggml_is_contiguous(src0) &&
                   ggml_is_contiguous(op) &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   op->nb[1] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_CUMSUM: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(src0, op) &&
                   src0->nb[0] == sizeof(float) &&
                   op->nb[0]   == sizeof(float) &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   op->ne[1] <= (int64_t)(UINT32_MAX / 256u) &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SOLVE_TRI: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            return src0->type == GGML_TYPE_F32 &&
                   src1->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) &&
                   src1->nb[0] == sizeof(float) &&
                   op->nb[0]   == sizeof(float) &&
                   src0->ne[0] == src0->ne[1] &&
                   src1->ne[1] == src0->ne[0] &&
                   op->ne[0] == src1->ne[0] &&
                   op->ne[1] == src1->ne[1] &&
                   src0->ne[2] == src1->ne[2] && src1->ne[2] == op->ne[2] &&
                   src0->ne[3] == src1->ne[3] && src1->ne[3] == op->ne[3] &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   op->ne[2] <= 65535 &&
                   op->ne[3] <= 65535 &&
                   src0->nb[3] <= (size_t)UINT32_MAX &&
                   src1->nb[3] <= (size_t)UINT32_MAX &&
                   op->nb[3]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_RWKV_WKV6: {
            const int64_t C      = op->ne[0];
            const int64_t HEADS  = op->src[1]->ne[1];
            const int64_t T      = op->src[1]->ne[2];
            const int64_t n_seqs = op->src[5]->ne[1];
            if (op->type != GGML_TYPE_F32 || HEADS <= 0 || n_seqs <= 0 || (C % HEADS) != 0 || (T % n_seqs) != 0) {
                return false;
            }
            for (int s = 0; s < 6; s++) {
                if (!op->src[s] || op->src[s]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[s])) {
                    return false;
                }
            }
            const int64_t S = C / HEADS;
            return S > 0 && S <= 256 && HEADS <= 65535 && n_seqs <= 65535 &&
                   (uint64_t)(T / n_seqs) * (uint64_t)C * sizeof(float) <= (uint64_t)UINT32_MAX &&
                   (uint64_t)S * (uint64_t)C * sizeof(float) <= (uint64_t)UINT32_MAX;
        }

        case GGML_OP_GATED_LINEAR_ATTN: {
            const int64_t C      = op->ne[0];
            const int64_t HEADS  = op->src[1]->ne[1];
            const int64_t T      = op->src[1]->ne[2];
            const int64_t n_seqs = op->src[4]->ne[1];
            if (op->type != GGML_TYPE_F32 || HEADS <= 0 || n_seqs <= 0 || (C % HEADS) != 0 || (T % n_seqs) != 0) {
                return false;
            }
            for (int s = 0; s < 5; s++) {
                if (!op->src[s] || op->src[s]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[s])) {
                    return false;
                }
            }
            const int64_t S = C / HEADS;
            return S > 0 && S <= 256 && HEADS <= 65535 && n_seqs <= 65535 &&
                   (uint64_t)(T / n_seqs) * (uint64_t)C * sizeof(float) <= (uint64_t)UINT32_MAX &&
                   (uint64_t)S * (uint64_t)C * sizeof(float) <= (uint64_t)UINT32_MAX;
        }

        case GGML_OP_RWKV_WKV7: {
            const int64_t C      = op->ne[0];
            const int64_t HEADS  = op->src[1]->ne[1];
            const int64_t T      = op->src[1]->ne[2];
            const int64_t n_seqs = op->src[6]->ne[1];
            if (op->type != GGML_TYPE_F32 || HEADS <= 0 || n_seqs <= 0 || (C % HEADS) != 0 || (T % n_seqs) != 0) {
                return false;
            }
            for (int s = 0; s < 7; s++) {
                if (!op->src[s] || op->src[s]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[s])) {
                    return false;
                }
            }
            const int64_t S = C / HEADS;
            return S > 0 && S <= 256 && HEADS <= 65535 && n_seqs <= 65535 &&
                   (uint64_t)(T / n_seqs) * (uint64_t)C * sizeof(float) <= (uint64_t)UINT32_MAX &&
                   (uint64_t)S * (uint64_t)C * sizeof(float) <= (uint64_t)UINT32_MAX;
        }

        case GGML_OP_DSV4_HC_COMB: {
            const struct ggml_tensor * mixes = op->src[0];
            const struct ggml_tensor * scale = op->src[1];
            const struct ggml_tensor * base  = op->src[2];
            const int32_t n_iter = op->op_params[1];
            return op->type == GGML_TYPE_F32 &&
                   mixes && mixes->type == GGML_TYPE_F32 &&
                   scale && scale->type == GGML_TYPE_F32 &&
                   base  && base->type  == GGML_TYPE_F32 &&
                   n_iter > 0 && mixes->ne[0] == 24 && op->ne[0] == 4 && op->ne[1] == 4;
        }

        case GGML_OP_DSV4_HC_PRE: {
            const struct ggml_tensor * x = op->src[0];
            const struct ggml_tensor * w = op->src[1];
            return op->type == GGML_TYPE_F32 &&
                   x && x->type == GGML_TYPE_F32 &&
                   w && w->type == GGML_TYPE_F32;
        }

        case GGML_OP_DSV4_HC_POST: {
            const struct ggml_tensor * x    = op->src[0];
            const struct ggml_tensor * res  = op->src[1];
            const struct ggml_tensor * post = op->src[2];
            const struct ggml_tensor * comb = op->src[3];
            return op->type == GGML_TYPE_F32 &&
                   x    && x->type    == GGML_TYPE_F32 &&
                   res  && res->type  == GGML_TYPE_F32 &&
                   post && post->type == GGML_TYPE_F32 &&
                   (!comb || comb->type == GGML_TYPE_F32) &&
                   res->ne[1] <= 65535;
        }

        case GGML_OP_LIGHTNING_INDEXER: {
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
            const int64_t n_embd = q->ne[0];
            const int64_t n_kv   = k->ne[2];
            const int64_t n_stream = q->ne[3];
            return n_embd > 0 && n_embd <= 512 &&
                   n_kv * 32 <= (int64_t)UINT32_MAX &&
                   n_stream <= 65535;
        }

        case GGML_OP_IM2COL: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (!src0 || !src1) return false;
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) return false;
            if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) return false;
            if (src1->type == GGML_TYPE_F16 && op->type != GGML_TYPE_F16) return false;
            if (src1->nb[0] != ggml_type_size(src1->type) || !ggml_is_contiguous(op)) return false;
            const bool is_2D = op->op_params[6] == 1;
            const int64_t OH = is_2D ? op->ne[2] : 1;
            const int64_t IC = is_2D ? src1->ne[2] : src1->ne[1];
            const int64_t KH = is_2D ? src0->ne[1] : 1;
            const int64_t KW = src0->ne[0];
            return OH <= 65535 && IC * KH * KW < (1 << 24);
        }

        case GGML_OP_IM2COL_3D: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (!src0 || !src1) return false;
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) return false;
            if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) return false;
            if (src1->nb[0] != ggml_type_size(src1->type) || !ggml_is_contiguous(op)) return false;
            const int64_t IC = op->op_params[9];
            if (IC <= 0) return false;
            const int64_t col_size = IC * src0->ne[2] * src0->ne[1] * src0->ne[0];
            return op->ne[2] <= 65535 && col_size < (1 << 24);
        }

        case GGML_OP_COL2IM_1D: {
            const struct ggml_tensor * src = op->src[0];
            if (!src || src->type != op->type) return false;
            if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_BF16) return false;
            if (!ggml_is_contiguous(src) || !ggml_is_contiguous(op)) return false;
            const int32_t s0 = op->op_params[0];
            const int64_t OC = op->op_params[1];
            return s0 > 0 && OC > 0 && (src->ne[0] % OC) == 0 &&
                   (s0 == 1 ? op->ne[0] <= (int64_t)(UINT32_MAX - 64u) : op->ne[0] < (1 << 24));
        }

        case GGML_OP_CONV_2D: {
            const struct ggml_tensor * knl = op->src[0];
            const struct ggml_tensor * src = op->src[1];
            if (!knl || !src || op->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32) return false;
            if (knl->type != GGML_TYPE_F32 && knl->type != GGML_TYPE_F16) return false;
            return op->ne[1] <= 65535 &&
                   (uint64_t)src->ne[0] * src->nb[0] <= (uint64_t)UINT32_MAX &&
                   (uint64_t)op->ne[0]  * op->nb[0]  <= (uint64_t)UINT32_MAX &&
                   (uint64_t)knl->ne[0] * knl->nb[0] <= (uint64_t)UINT32_MAX;
        }

        case GGML_OP_CONV_3D: {
            const struct ggml_tensor * knl = op->src[0];
            const struct ggml_tensor * src = op->src[1];
            if (!knl || !src || op->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32) return false;
            if (knl->type != GGML_TYPE_F32 && knl->type != GGML_TYPE_F16) return false;
            const int64_t IC = op->op_params[9];
            return IC > 0 && op->ne[1] <= 65535 &&
                   (uint64_t)IC * knl->nb[3] <= (uint64_t)UINT32_MAX &&
                   (uint64_t)src->ne[0] * src->nb[0] <= (uint64_t)UINT32_MAX &&
                   (uint64_t)op->ne[0]  * op->nb[0]  <= (uint64_t)UINT32_MAX &&
                   (uint64_t)knl->ne[0] * knl->nb[0] <= (uint64_t)UINT32_MAX;
        }

        case GGML_OP_CONV_2D_DW: {
            const struct ggml_tensor * knl = op->src[0];
            const struct ggml_tensor * src = op->src[1];
            if (!knl || !src || op->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32) return false;
            if (knl->type != GGML_TYPE_F32 && knl->type != GGML_TYPE_F16) return false;
            return op->ne[1] <= 65535 &&
                   (uint64_t)src->ne[0] * src->nb[0] <= (uint64_t)UINT32_MAX &&
                   (uint64_t)op->ne[0]  * op->nb[0]  <= (uint64_t)UINT32_MAX &&
                   (uint64_t)knl->ne[0] * knl->nb[0] <= (uint64_t)UINT32_MAX;
        }

        case GGML_OP_CONV_TRANSPOSE_1D: {
            const struct ggml_tensor * knl = op->src[0];
            const struct ggml_tensor * src = op->src[1];
            if (!knl || !src || op->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32) return false;
            if (knl->type != GGML_TYPE_F32 && knl->type != GGML_TYPE_F16) return false;
            const int32_t s0 = op->op_params[0];
            const int32_t p0 = op->op_params[1];
            const int32_t d0 = op->op_params[2];
            return s0 > 0 && p0 == 0 && d0 == 1 &&
                   src->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   op->ne[0] < (1 << 24);
        }

        case GGML_OP_CONV_TRANSPOSE_2D: {
            const struct ggml_tensor * knl = op->src[0];
            const struct ggml_tensor * src = op->src[1];
            if (!knl || !src || op->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32) return false;
            if (knl->type != GGML_TYPE_F32 && knl->type != GGML_TYPE_F16) return false;
            const int32_t stride = op->op_params[0];
            return stride > 0 &&
                   src->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   op->ne[0] < (1 << 24) && op->ne[1] <= 65535;
        }

        case GGML_OP_POOL_1D: {
            const struct ggml_tensor * src = op->src[0];
            if (!src || op->type != GGML_TYPE_F32) return false;
            if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16) return false;
            const int32_t op_mode = op->op_params[0];
            return (op_mode == GGML_OP_POOL_MAX || op_mode == GGML_OP_POOL_AVG) &&
                   src->nb[0] == ggml_type_size(src->type) && op->nb[0] == sizeof(float) &&
                   ggml_is_contiguous(src) && ggml_is_contiguous(op);
        }

        case GGML_OP_POOL_2D: {
            const struct ggml_tensor * src = op->src[0];
            if (!src || op->type != GGML_TYPE_F32) return false;
            if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16) return false;
            const int32_t op_mode = op->op_params[0];
            return (op_mode == GGML_OP_POOL_MAX || op_mode == GGML_OP_POOL_AVG) &&
                   src->nb[0] == ggml_type_size(src->type) && op->nb[0] == sizeof(float) &&
                   ggml_is_contiguous(src) && ggml_is_contiguous(op) &&
                   op->ne[1] <= 65535;
        }

        case GGML_OP_GROUP_NORM: {
            const struct ggml_tensor * src = op->src[0];
            if (!src || src->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            const int32_t n_groups = op->op_params[0];
            if (n_groups <= 0) return false;
            const int64_t c_per_g = (src->ne[2] + n_groups - 1) / n_groups;
            return c_per_g * src->ne[1] * src->ne[0] < (1 << 24);
        }

        case GGML_OP_UPSCALE: {
            const struct ggml_tensor * src = op->src[0];
            if (!src || src->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            const int32_t mode_flags = op->op_params[0];
            const int32_t mode = mode_flags & 0xFF;
            if (mode != GGML_SCALE_MODE_NEAREST && mode != GGML_SCALE_MODE_BILINEAR && mode != GGML_SCALE_MODE_BICUBIC) {
                return false;
            }
            if ((mode_flags & GGML_SCALE_FLAG_ANTIALIAS) && mode != GGML_SCALE_MODE_BILINEAR) {
                return false;
            }
            return op->ne[1] <= 65535;
        }

        case GGML_OP_PAD_REFLECT_1D: {
            const struct ggml_tensor * src = op->src[0];
            return src && src->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        }

        case GGML_OP_TIMESTEP_EMBEDDING: {
            const struct ggml_tensor * src = op->src[0];
            return src && src->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   op->op_params[0] > 0 && op->op_params[1] > 0;
        }

        case GGML_OP_GET_ROWS_BACK: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            return src0 && src1 && op->type == GGML_TYPE_F32 &&
                   (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                   src1->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op) && ggml_is_contiguous(src1) &&
                   src0->nb[0] == ggml_type_size(src0->type) &&
                   op->ne[0] == src0->ne[0] && op->ne[2] == 1 && op->ne[3] == 1;
        }

        case GGML_OP_REPEAT_BACK: {
            const struct ggml_tensor * src = op->src[0];
            return src && src->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_can_repeat(op, src) &&
                   (uint64_t)op->ne[1] * src->nb[1] <= (uint64_t)UINT32_MAX &&
                   (uint64_t)op->ne[2] * src->nb[2] <= (uint64_t)UINT32_MAX &&
                   (uint64_t)op->ne[3] * src->nb[3] <= (uint64_t)UINT32_MAX;
        }

        case GGML_OP_SILU_BACK: {
            const struct ggml_tensor * grad = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            return grad && src1 &&
                   (grad->type == GGML_TYPE_F32 || grad->type == GGML_TYPE_F16) &&
                   src1->type == grad->type && op->type == grad->type &&
                   ggml_are_same_shape(grad, src1) && ggml_are_same_shape(src1, op) &&
                   ggml_is_contiguous_1(grad) && ggml_is_contiguous_1(src1) && ggml_is_contiguous_1(op);
        }

        case GGML_OP_RMS_NORM_BACK: {
            const struct ggml_tensor * dz = op->src[0];
            const struct ggml_tensor * x  = op->src[1];
            return dz && x && dz->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(dz, op) && ggml_are_same_shape(dz, x) &&
                   dz->nb[0] == sizeof(float) && x->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   (uint64_t)dz->ne[1] * 256u <= (uint64_t)UINT32_MAX;
        }

        case GGML_OP_SOFT_MAX_BACK: {
            const struct ggml_tensor * dy = op->src[0];
            const struct ggml_tensor * y  = op->src[1];
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *)op->op_params + 1, sizeof(float));
            return dy && y && dy->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(dy, op) && ggml_are_same_shape(dy, y) &&
                   ggml_is_contiguous(dy) && ggml_is_contiguous(y) && ggml_is_contiguous(op) &&
                   max_bias == 0.0f;
        }

        case GGML_OP_CROSS_ENTROPY_LOSS: {
            const struct ggml_tensor * s0 = op->src[0];
            const struct ggml_tensor * s1 = op->src[1];
            return s0 && s1 && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(s0, s1) && ggml_is_scalar(op) &&
                   ggml_is_contiguous_1(s0) && ggml_is_contiguous_1(s1) &&
                   ggml_nrows(s0) <= (int64_t)UINT32_MAX;
        }

        case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
            const struct ggml_tensor * g  = op->src[0];
            const struct ggml_tensor * s0 = op->src[1];
            const struct ggml_tensor * s1 = op->src[2];
            return g && s0 && s1 &&
                   g->type == GGML_TYPE_F32 && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(s0, s1) && ggml_are_same_shape(s0, op) &&
                   ggml_is_contiguous(g) && ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(op);
        }

        case GGML_OP_OPT_STEP_ADAMW: {
            const struct ggml_tensor * w = op->src[0];
            const struct ggml_tensor * g = op->src[1];
            const struct ggml_tensor * m = op->src[2];
            const struct ggml_tensor * v = op->src[3];
            const struct ggml_tensor * p = op->src[4];
            if (!w || !g || !m || !v || !p) return false;
            if (w->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32 ||
                v->type != GGML_TYPE_F32 || p->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(w, g) || !ggml_are_same_shape(w, m) || !ggml_are_same_shape(w, v)) return false;
            if (w->nb[0] != sizeof(float) || ggml_nelements(p) != 7 || !ggml_is_contiguous(p)) return false;
            return ggml_are_same_stride(w, g) && ggml_are_same_stride(w, m) && ggml_are_same_stride(w, v);
        }

        case GGML_OP_OPT_STEP_SGD: {
            const struct ggml_tensor * w = op->src[0];
            const struct ggml_tensor * g = op->src[1];
            const struct ggml_tensor * p = op->src[2];
            if (!w || !g || !p) return false;
            if (w->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || p->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(w, g) || w->nb[0] != sizeof(float) || ggml_nelements(p) != 2 || !ggml_is_contiguous(p)) return false;
            return ggml_are_same_stride(w, g);
        }

        case GGML_OP_GATED_DELTA_NET: {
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

        case GGML_OP_FLASH_ATTN_EXT: {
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

        default:
            return false;
    }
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

static const char * arch_label(spasm_arch arch) {
    switch (arch) {
        case SPASM_ARCH_RDNA4_GFX1200:  return "gfx1200";
        case SPASM_ARCH_RDNA4_GFX1201:  return "gfx1201";
        case SPASM_ARCH_RDNA35_GFX1150: return "gfx1150";
        case SPASM_ARCH_RDNA35_GFX1151: return "gfx1151";
        case SPASM_ARCH_RDNA35_GFX1152: return "gfx1152";
        case SPASM_ARCH_RDNA35_GFX1153: return "gfx1153";
        default:                        return "unknown";
    }
}

ggml_backend_reg_t ggml_backend_spasm_reg(void) {
    if (!g_reg_initialized) {
        g_reg_initialized = true;
        g_spasm_reg.iface = spasm_reg_i;

        if (spasm_ctx_create(&g_reg_ctx.ctx) != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: spasm_ctx_create failed: %s\n", spasm_last_error());
            return &g_spasm_reg;
        }

        const char * offload_env = getenv("GGML_OP_OFFLOAD_MIN_BATCH");
        const int min_batch = offload_env ? atoi(offload_env) : 32;
        const uint32_t total = spasm_ctx_device_count(g_reg_ctx.ctx);
        for (uint32_t i = 0; i < total && g_reg_ctx.n_devices < SPASM_MAX_DEVICES; i++) {
            spasm_arch arch = SPASM_ARCH_UNKNOWN;
            if (spasm_ctx_device_arch(g_reg_ctx.ctx, i, &arch) != SPASM_OK) {
                continue;
            }
            if (!arch_is_rdna4(arch) && !arch_is_rdna35(arch)) {
                continue;
            }

            size_t slot = g_reg_ctx.n_devices++;
            struct spasm_ggml_device_ctx * dctx = &g_reg_ctx.dev_ctxs[slot];
            dctx->ctx           = g_reg_ctx.ctx;
            dctx->dev           = NULL;
            dctx->spasm_dev_idx = i;
            dctx->arch          = arch;
            dctx->op_offload_min_batch_size = min_batch;
            spasm_ctx_device_cu_count(g_reg_ctx.ctx, i, &dctx->cu_count);
            spasm_ctx_device_vram_bytes(g_reg_ctx.ctx, i, &dctx->vram_total);
            spasm_ctx_device_pci_bus_id(g_reg_ctx.ctx, i, dctx->pci_bus_id, sizeof(dctx->pci_bus_id));

            snprintf(dctx->name, sizeof(dctx->name), "SPASM%zu", slot);
            snprintf(dctx->host_name, sizeof(dctx->host_name), "SPASM%zu_Host", slot);
            snprintf(dctx->description, sizeof(dctx->description),
                     "SPASM %s (%s, %u CUs, %s)",
                     arch_is_rdna35(dctx->arch) ? "RDNA3.5" : "RDNA4",
                     arch_label(dctx->arch), dctx->cu_count,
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
