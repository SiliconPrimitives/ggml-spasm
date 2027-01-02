#ifndef GGML_SPASM_INTERNAL_H
#define GGML_SPASM_INTERNAL_H

#define _POSIX_C_SOURCE 200809L

#include "ggml.h"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "ggml-impl.h"
#pragma GCC diagnostic pop
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-const-variable"
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#pragma GCC diagnostic pop

#include <spasm/spasm.h>

extern const uint8_t spasm_kernels_sppk_start[];
extern const uint8_t spasm_kernels_sppk_end[];

enum ggml_spasm_uarch {
    GGML_SPASM_UARCH_UNKNOWN  = 0,
    GGML_SPASM_UARCH_RDNA35   = 1,
    GGML_SPASM_UARCH_RDNA4    = 2,
    GGML_SPASM_UARCH_PORTABLE = 3,
    GGML_SPASM_UARCH_NV_SM75  = 4,
    GGML_SPASM_UARCH_GCN5     = 5,
};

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

struct ka_vec_binop {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t n_vec4;
    uint32_t op_id;
    float    scale;
    float    bias;
};

struct ka_binop_bcast0 {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t n_vec4;
    uint32_t op_id;
    uint32_t nb_a1;
    uint32_t nb_b1;
    uint32_t nb_c1;
    uint32_t nb_a2;
    uint32_t nb_b2;
    uint32_t nb_c2;
    uint32_t pad[2];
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

struct ka_quantize_softcap_q8_1 {
    uint64_t ptr_src;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint32_t n_blks;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t n_cols;
    uint32_t k_bytes;
    uint32_t flags;
    float    in_scale;
    float    out_scale;
    float    neg_2s_l2e;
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

struct ka_quantize_q8_k {
    uint64_t ptr_src;
    uint64_t ptr_qs;
    uint64_t ptr_d;
    uint64_t ptr_bsums;
    uint32_t n_sbs;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t n_cols;
    uint32_t k_bytes;
    uint32_t pad;
};

struct ka_mul_mat_q8_k {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_d;
    uint64_t ptr_bsums;
    uint64_t ptr_c;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t r2_shift;
    uint32_t m;
    uint32_t n;
    uint64_t ptr_a_up;
};

struct ka_mm_q8_k_mmi_grp {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_d;
    uint64_t ptr_bsums;
    uint64_t ptr_c;
    uint64_t ptr_tiles;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t m;
    uint64_t ptr_a_up;
};

struct ka_mm_q8_1_mmi_grp {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint64_t ptr_c;
    uint64_t ptr_tiles;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t m;
    uint64_t ptr_a_up;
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

struct ka_dequant_iq_f16 {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint64_t ptr_lut;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t pad[6];
};

struct ka_inkling_ctrl {
    uint64_t ptr_cur;
    uint64_t ptr_msg;
    uint64_t ptr_f;
    uint64_t ptr_g;
    uint64_t ptr_dst;
    uint32_t d;
    uint32_t cur_nb1;
    uint32_t msg_nb1;
    uint32_t dst_nb1;
    uint32_t pad[2];
};

struct ka_inkling_ctrl_down {
    uint64_t ptr_cur;
    uint64_t ptr_msg;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint32_t d;
    float    eps;
    float    inv_d;
    uint32_t w_nb1;
    uint32_t cur_nb1;
    uint32_t msg_nb1;
    uint32_t dst_nb1;
    uint32_t pad;
};

struct ka_inkling_ctrl_apply {
    uint64_t ptr_cur;
    uint64_t ptr_msg;
    uint64_t ptr_gate;
    uint64_t ptr_wg;
    uint64_t ptr_wf;
    uint64_t ptr_dst;
    uint32_t d;
    uint32_t cur_nb1;
    uint32_t msg_nb1;
    uint32_t dst_nb1;
    uint32_t cur_nb0;
    uint32_t msg_nb0;
    uint32_t pad[2];
};

struct ka_inkling_rel_bias {
    uint64_t ptr_w;
    uint64_t ptr_r;
    uint64_t ptr_sink;
    uint64_t ptr_dst;
    uint32_t m_src;
    uint32_t r_nb1;
    uint32_t r_nb2;
    uint32_t s_nb1;
    uint32_t s_nb2;
    uint32_t d_nb1;
    uint32_t d_nb2;
    uint32_t pad;
};

struct ka_ssm_conv_state {
    uint64_t ptr_past;
    uint64_t ptr_cur;
    uint64_t ptr_w;
    uint64_t ptr_state;
    uint64_t ptr_dst;
    uint32_t n_vec4;
    uint32_t do_silu;
    uint32_t pad[4];
};

struct ka_dflash2_conv {
    uint64_t ptr_hidden;
    uint64_t ptr_dyn;
    uint64_t ptr_base;
    uint64_t ptr_dst;
    uint32_t h;
    uint32_t n_taps;
    uint32_t block_size;
    uint32_t n_blocks;
    uint32_t group_shift_vec4;
    uint32_t dyn_nb_tap;
    uint32_t dyn_nb_tok;
    uint32_t h_bytes;
};

struct ka_shared_expert_gate {
    uint64_t ptr_cur;
    uint64_t ptr_w;
    uint64_t ptr_shexp;
    uint64_t ptr_moe;
    uint64_t ptr_dst;
    uint32_t n_vec4;
    uint32_t cur_nb1;
    uint32_t shexp_nb1;
    uint32_t moe_nb1;
    uint32_t dst_nb1;
    uint32_t pad;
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
    uint32_t ne1;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint32_t pad[2];
};

struct ka_inkling_mix {
    uint64_t ptr_states;
    uint64_t ptr_queries;
    uint64_t ptr_dst;
    uint32_t D;
    uint32_t K;
    uint32_t Q;
    float    scale;
    uint32_t s_nb1;
    uint32_t s_nb2;
    uint32_t q_nb1;
    uint32_t q_nb2;
    uint32_t o_nb1;
    uint32_t o_nb2;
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

struct ka_sigmoid_strided_mul {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t a_nb1;
    uint32_t a_nb2;
    uint32_t b_nb1;
    uint32_t b_nb2;
    uint32_t d_nb1;
    uint32_t d_nb2;
    uint32_t pad;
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
    uint64_t ptr_lut;
};

struct ka_mul_mat_id_iq_q8_1_wmma64 {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint64_t ptr_c;
    uint64_t ptr_tiles;
    uint64_t ptr_lut;
    uint32_t k_blks;
    uint32_t m;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t b_ne1;
    uint32_t pad;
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

struct ka_attn_qkv_prep {
    uint64_t ptr_q_in;
    uint64_t ptr_q_out;
    uint64_t ptr_q_w;
    uint64_t ptr_k_in;
    uint64_t ptr_k_dst;
    uint64_t ptr_k_w;
    uint64_t ptr_v_in;
    uint64_t ptr_v_dst;
    uint64_t ptr_pos;
    uint64_t ptr_ff;
    uint64_t ptr_k_idx;
    uint64_t ptr_v_idx;
    uint32_t ne0;
    uint32_t hq;
    uint32_t hkv;
    uint32_t hv;
    uint32_t n_dims;
    uint32_t flags;
    float    eps;
    float    inv_ne0;
    uint32_t q_in_nb1;
    uint32_t q_in_nb2;
    uint32_t q_out_nb1;
    uint32_t q_out_nb2;
    uint32_t k_in_nb1;
    uint32_t k_in_nb2;
    uint32_t k_dst_nb1;
    uint32_t k_dst_nb2;
    uint32_t v_in_nb1;
    uint32_t v_in_nb2;
    uint32_t v_dst_nb1;
    uint32_t v_dst_nb2;
    uint32_t pos_nb0;
    uint32_t k_idx_nb0;
    uint32_t v_idx_nb0;
    uint32_t pos_plane_bytes;
    float    freq_scale;
    float    log2_th_scale;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    uint32_t pad[2];
};

struct ka_logit_softcap {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n;
    float    in_scale;
    float    out_scale;
    uint32_t flags;
};

struct ka_hc_write_mix {
    uint64_t ptr_streams;
    uint64_t ptr_update;
    uint64_t ptr_mix;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint32_t L;
    uint32_t mode;
};

struct ka_ssm_conv_prefill {
    uint64_t ptr_past;
    uint64_t ptr_q;
    uint64_t ptr_k;
    uint64_t ptr_v;
    uint64_t ptr_w;
    uint64_t ptr_state;
    uint64_t ptr_dst;
    uint32_t D;
    uint32_t d_q;
    uint32_t d_qk;
    uint32_t n_tok;
    uint32_t do_silu;
    uint32_t pad;
};

struct ka_hc_read_rms_mul {
    uint64_t ptr_streams;
    uint64_t ptr_hc_w;
    uint64_t ptr_norm_w;
    uint64_t ptr_dst;
    uint32_t D;
    float    eps;
    uint32_t N;
    float    inv_D;
};

struct ka_dense_gate_up_glu_q8_1 {
    uint64_t ptr_gate;
    uint64_t ptr_up;
    uint64_t ptr_qs_in;
    uint64_t ptr_ds_in;
    uint64_t ptr_c;
    uint64_t ptr_qs_out;
    uint64_t ptr_ds_out;
    uint32_t K;
    uint32_t nb01;
    uint32_t M;
    uint32_t op_id;
    uint32_t pad[2];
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

struct ka_allreduce_f32 {
    uint64_t ptr_tensor;
    uint64_t ptr_slot;
    uint32_t n;
    uint32_t mode;
    uint32_t pad[2];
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
    uint64_t ptr_gate;
    uint32_t gate_nb1;
    uint32_t gate_nb2;
    uint32_t gate_nb3;
    uint32_t pad2;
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

struct ka_repeat_flat {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n_out;
    uint32_t dst_ne0;
    uint32_t recip_ne0;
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

struct ka_kpool_sync {
    uint64_t ptr_k_src;
    uint64_t ptr_ids;
    uint64_t ptr_shadow_k;
    uint64_t ptr_shadow_id;
    uint64_t ptr_dirty0;
    uint64_t ptr_dirty1;
    uint32_t n_pool;
    uint32_t prev_n_pool;
    uint32_t k_nb1;
    uint32_t row_bytes;
    uint32_t flags;
    uint32_t pad[3];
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
    uint64_t ptr_wscale;
};

struct ka_mmi_w64_64x32 {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint64_t ptr_tiles;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t m;
    uint32_t n_experts;
    uint32_t pad0;
    uint64_t ptr_wscale;
};

struct ka_mmi_q8_1_w32_grp {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint64_t ptr_c;
    uint64_t ptr_tiles;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t m;
    uint32_t n_experts;
    uint32_t b_ne1;
    uint32_t b_col_stride;
    uint32_t pad0;
    uint64_t ptr_wscale;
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

struct ka_mul_mat_id_gate_up_swiglu {
    uint64_t ptr_gate;
    uint64_t ptr_up;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint64_t ptr_c;
    uint64_t ptr_out_qs;
    uint64_t ptr_out_ds;
    uint64_t ptr_ids;
    uint32_t k;
    uint32_t m;
    uint32_t nb01_g;
    uint32_t nb02_g;
    uint32_t nb01_u;
    uint32_t nb02_u;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t ids_nb0;
    uint32_t ids_nb1;
    uint32_t b_ne1;
    uint32_t b_col_stride;
    uint32_t n_used;
    uint32_t pad[3];
};

/* ========================================================================= */
/* Internal backend state                                                    */
/* ========================================================================= */

#define SPASM_DMA_STAGING_BYTES (4u * 1024u * 1024u)

#define SPASM_REPACK_MAX_ENTRIES 4096u

enum spasm_repack_layout {
    SPASM_REPACK_NONE    = 0,
    SPASM_REPACK_T16     = 1, /* RDNA 3.5: 16-row x 16B coalesced GPU loads */
    SPASM_REPACK_CPU_K16 = 2, /* CPU (AVX-512/AVX2/NEON/SVE): 16-row x 4B SIMD-lane transpose */
};

struct spasm_repack_entry {
    uint64_t       va;
    size_t         nbytes;
    int64_t        k;
    int64_t        m;
    enum ggml_type type;
    uint8_t        layout;
};

struct spasm_ggml_device_ctx {
    spasm_ctx    * ctx;
    spasm_pack   * pack;
    spasm_device * dev;
    spasm_queue  * copy_queue;
    spasm_queue  * dma_queue;
    spasm_buffer * dma_staging;
    spasm_kernel * k_dma_copy;
    spasm_buffer * iq_lut_buf;
    uint64_t       iq_lut_va;
    uint32_t       spasm_dev_idx;
    uint32_t       cu_count;
    enum ggml_spasm_uarch arch;
    uint64_t       vram_total;
    uint64_t       buf_free_gen;
    uint64_t       kpool_inval_gen;
    struct {
        uint64_t va_lo;
        uint64_t va_hi;
    } kpool_ranges[16];
    uint32_t       kpool_range_count;
    int            op_offload_min_batch_size;
    struct spasm_repack_entry * repack_entries;
    uint32_t       repack_count;
    uint32_t       repack_cap;
    size_t         repack_total_bytes;
    double         repack_total_us;
    char           model[32];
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
    int32_t  node_idx;
};

#define SPASM_ASYNC_STAGING_BYTES (4u * 1024u * 1024u)
#define SPASM_DEFERRED_GET_MAX    64u
#define SPASM_GRAPH_CACHE_SLOTS   16u

struct spasm_graph_cache_entry {
    uint64_t       uid;
    uint64_t       hash_lo;
    uint64_t       hash_hi;
    uint64_t       scratch_gen;
    uint64_t       buf_free_gen;
    uint64_t       kpool_inval_gen;
    uint64_t       last_use;
    uint64_t       last_replay_sync_gen;
    int            n_nodes;
    spasm_cmdbuf * cmdbuf;
    uint32_t       n_dispatches;
    uint32_t       n_concurrent;
    bool           inval_kpool;
};

#define SPASM_KPOOL_SHADOW_MAX_SLOTS 16u
#define SPASM_KPOOL_SHADOW_MAX_BYTES (192u * 1024u * 1024u)

struct spasm_kpool_shadow {
    uint64_t       k_va;
    uint64_t       k_va_hi;
    uint32_t       k_nb1;
    uint32_t       row_bytes;
    enum ggml_type k_type;
    spasm_buffer * shadow_k;
    uint64_t       shadow_k_va;
    spasm_buffer * shadow_ids;
    uint64_t       shadow_ids_va;
    uint32_t       cap_n_pool;
    uint32_t       synced_n_pool;
    uint64_t       inval_gen;
    uint64_t       buf_free_gen;
    uint64_t       last_use;
    bool           valid;
    uint64_t       dirty_va[2];
    uint32_t       dirty_n[2];
    bool           dirty_i64[2];
    uint32_t       n_dirty_srcs;
};

struct spasm_deferred_get {
    void       * dst;
    const void * src;
    size_t       size;
    size_t       n_copies;
    size_t       stride_dst;
    size_t       stride_src;
};

#define SPASM_KSLOT_HT_SIZE 2048u
#define SPASM_KSLOT_HT_MASK (SPASM_KSLOT_HT_SIZE - 1u)

struct spasm_kslot {
    const char   * name;
    const char   * defines;
    spasm_kernel * kern;
    bool           failed;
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
    uint64_t       scratch_gen;
    uint64_t       sync_gen;
    uint64_t       graph_cache_clock;
    struct spasm_graph_cache_entry graph_cache[SPASM_GRAPH_CACHE_SLOTS];

    spasm_event  * ev_compute_done;
    spasm_event  * ev_dma_done;
    spasm_buffer * async_staging;
    uint8_t      * async_staging_ptr;
    uint64_t       async_staging_va;
    size_t         async_staging_cursor;
    bool           dma_pending;
    struct spasm_deferred_get deferred_gets[SPASM_DEFERRED_GET_MAX];
    uint32_t       n_deferred_gets;

    spasm_buffer * p2p_staging;
    uint64_t       p2p_staging_va;
    size_t         p2p_staging_size;
    spasm_event  * ev_p2p_ready;
    bool           p2p_in_flight;

    spasm_buffer * q8_1_scratch;
    uint64_t       q8_1_scratch_va;
    size_t         q8_1_scratch_size;
    spasm_buffer * q8_1_glu_scratch;
    uint64_t       q8_1_glu_scratch_va;
    size_t         q8_1_glu_scratch_size;
    spasm_buffer * src1_f32_scratch;
    uint64_t       src1_f32_scratch_va;
    size_t         src1_f32_scratch_size;
    spasm_buffer * dflash2_dyn_scratch;
    uint64_t       dflash2_dyn_scratch_va;
    size_t         dflash2_dyn_scratch_size;
    bool           q8_1_valid;
    uint8_t        q8_1_mode; /* 0 = Q8_1, 1 = Q8_K flat, 2 = Q8_K tile8-packed */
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

    struct spasm_ref_slot * ref_table;
    uint32_t ref_cap;
    uint32_t ref_epoch;

    struct spasm_kpool_shadow kpool_shadows[SPASM_KPOOL_SHADOW_MAX_SLOTS];
    uint32_t kpool_shadow_count;
    size_t   kpool_shadow_bytes;
    uint64_t kpool_shadow_clock;
    bool     graph_skip_replay_capture;
    bool     graph_inval_kpool;
    bool     kpool_handled_this_node;
    bool     in_graph_compute;

    struct spasm_kslot kslots[SPASM_KSLOT_HT_SIZE];
    uint32_t           kslot_count;
};


struct spasm_ggml_reg_ctx {
    spasm_ctx  * ctx;
    spasm_pack * pack;
    size_t       n_devices;
    struct spasm_ggml_device_ctx dev_ctxs[SPASM_MAX_DEVICES];
    struct ggml_backend_device   devices[SPASM_MAX_DEVICES];
};


struct spasm_qkv_prep_plan {
    int trigger_idx;
    uint32_t ne0;
    uint32_t hq;
    uint32_t hkv;
    uint32_t hv;
    uint32_t n_tok;
    uint32_t q_fwht;
    uint32_t k_fwht;
    uint32_t v_fwht;
    float    eps;
    const struct ggml_tensor * q_in;
    struct ggml_tensor       * q_out;
    const struct ggml_tensor * q_w;
    const struct ggml_tensor * q_rms;
    const struct ggml_tensor * k_in;
    struct ggml_tensor       * k_dst;
    const struct ggml_tensor * k_w;
    const struct ggml_tensor * k_rms;
    const struct ggml_tensor * k_idx;
    const struct ggml_tensor * v_in;
    struct ggml_tensor       * v_dst;
    const struct ggml_tensor * v_rms;
    const struct ggml_tensor * v_idx;
    const struct ggml_tensor * rope_node;
    bool q_has_rope;
    bool k_has_rope;
    uint32_t q_in_nb1;
    uint32_t q_in_nb2;
    uint32_t q_out_nb1;
    uint32_t q_out_nb2;
    uint32_t k_in_nb1;
    uint32_t k_in_nb2;
    uint32_t v_in_nb1;
    uint32_t v_in_nb2;
};


/* Shared tiny inline helpers */
static inline uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline int spasm_profile_mode(void) {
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

static inline uint64_t tensor_va(const struct ggml_tensor * t) {
    return (uint64_t)(uintptr_t)t->data;
}

static inline bool arch_is_rdna35(enum ggml_spasm_uarch arch) {
    return arch == GGML_SPASM_UARCH_RDNA35;
}

static inline bool arch_is_rdna4(enum ggml_spasm_uarch arch) {
    return arch == GGML_SPASM_UARCH_RDNA4;
}

static inline bool arch_is_rdna(enum ggml_spasm_uarch arch) {
    return arch == GGML_SPASM_UARCH_RDNA35 || arch == GGML_SPASM_UARCH_RDNA4;
}

static inline bool arch_is_gcn5(enum ggml_spasm_uarch arch) {
    return arch == GGML_SPASM_UARCH_GCN5;
}

static inline bool arch_is_amd_gpu(enum ggml_spasm_uarch arch) {
    return arch_is_rdna(arch) || arch_is_gcn5(arch);
}

static inline bool arch_is_nv(enum ggml_spasm_uarch arch) {
    return arch == GGML_SPASM_UARCH_NV_SM75;
}

static inline bool arch_is_gpu(enum ggml_spasm_uarch arch) {
    return arch_is_rdna(arch) || arch_is_gcn5(arch) || arch_is_nv(arch);
}

static inline bool arch_is_portable(enum ggml_spasm_uarch arch) {
    return arch == GGML_SPASM_UARCH_PORTABLE;
}

static inline bool arch_is_unified_cpu_mem(enum ggml_spasm_uarch arch) {
    return arch == GGML_SPASM_UARCH_RDNA35 || arch == GGML_SPASM_UARCH_GCN5 || arch == GGML_SPASM_UARCH_PORTABLE;
}

/* Hardware capability predicates mirroring `spasm_isa::ArchCaps` */
static inline bool arch_has_unaligned_vec4(enum ggml_spasm_uarch arch) {
    return !arch_is_nv(arch);
}

static inline bool arch_has_fp16_2x(enum ggml_spasm_uarch arch) {
    return arch_is_gpu(arch);
}

static inline bool arch_has_gpu_dot4(enum ggml_spasm_uarch arch) {
    return arch_is_rdna(arch) || arch_is_nv(arch);
}

static inline bool arch_has_wmma(enum ggml_spasm_uarch arch) {
    return arch_is_rdna(arch) || arch_is_nv(arch);
}

static inline uint32_t arch_native_wave_size(enum ggml_spasm_uarch arch) {
    return arch_is_gcn5(arch) ? 64u : 32u;
}


#define SPASM_K(bctx, lbl)           spasm_kslot_lookup((bctx), (lbl), NULL)
#define SPASM_KD(bctx, lbl, d)       spasm_kslot_lookup((bctx), (lbl), (d))
#define SPASM_KRDNA(bctx, lbl)       (arch_is_rdna((bctx)->dev_ctx->arch) ? spasm_kslot_lookup((bctx), (lbl), NULL) : NULL)
#define SPASM_KRDNAD(bctx, lbl, d)   (arch_is_rdna((bctx)->dev_ctx->arch) ? spasm_kslot_lookup((bctx), (lbl), (d)) : NULL)
#define SPASM_KMM(bctx, lbl)         ((bctx)->has_wmma_mm ? spasm_kslot_lookup((bctx), (lbl), NULL) : NULL)
#define SPASM_KMMD(bctx, lbl, d)     ((bctx)->has_wmma_mm ? spasm_kslot_lookup((bctx), (lbl), (d)) : NULL)
#define SPASM_KR4(bctx, lbl)         ((bctx)->has_wmma_rdna4 ? spasm_kslot_lookup((bctx), (lbl), NULL) : NULL)


/* ========================================================================= */
/* Cross-module internal declarations                                        */
/* ========================================================================= */

/* src/spasm_core.c */
bool claim_q8_1_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes);
enum ggml_status dispatch_async(struct spasm_ggml_backend_ctx * bctx, struct spasm_kslot * slot, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z, uint16_t wg_x, uint16_t wg_y, uint16_t wg_z, uint32_t lds_bytes, const void * kernarg, size_t kernarg_size);

/* Dispatch a single-wave `.spcl` kernel processing `tile` elements per workgroup (wg_x = 32 on RDNA). */
static inline enum ggml_status dispatch_spcl_tile_w(
    struct spasm_ggml_backend_ctx * bctx,
    struct spasm_kslot * slot,
    uint32_t n, uint32_t tile, uint32_t waves,
    uint32_t groups_y, uint32_t groups_z,
    const void * kernarg, size_t kernarg_size
) {
    const uint32_t wg_x = waves * 32u;
    const uint32_t groups_x = n ? ((n + tile - 1u) / tile) : 1u;
    return dispatch_async(bctx, slot, groups_x * wg_x, groups_y, groups_z, wg_x, 1u, 1u, 0u, kernarg, kernarg_size);
}
static inline enum ggml_status dispatch_spcl_tile(
    struct spasm_ggml_backend_ctx * bctx,
    struct spasm_kslot * slot,
    uint32_t n, uint32_t tile,
    uint32_t groups_y, uint32_t groups_z,
    const void * kernarg, size_t kernarg_size
) {
    return dispatch_spcl_tile_w(bctx, slot, n, tile, 1u, groups_y, groups_z, kernarg, kernarg_size);
}
bool ensure_dflash2_dyn_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes);
bool ensure_q8_1_glu_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes);
bool ensure_q8_1_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes);
bool ensure_src1_f32_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes);
uint64_t iq_lut_va_for_type(struct spasm_ggml_device_ctx * dctx, enum ggml_type type);
uint64_t q8_1_tensor_va_span(const struct ggml_tensor * t);
void spasm_backend_synchronize(ggml_backend_t backend);
void spasm_kpool_note_set_rows(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * dst, const struct ggml_tensor * idx);
void spasm_kpool_note_write(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * dst);
bool spasm_kpool_shadow_enabled(void);
struct spasm_kslot * spasm_kslot_lookup(const struct spasm_ggml_backend_ctx * cbctx, const char * name, const char * defines);
bool spasm_repack_lookup_t16(const struct spasm_ggml_device_ctx * dctx, uint64_t va, enum ggml_type type, int64_t k, int64_t m, size_t nb01);
bool spasm_repack_lookup_cpu(const struct spasm_ggml_device_ctx * dctx, uint64_t va, enum ggml_type type, int64_t k, int64_t m, size_t nb01);

/* src/spasm_mm.c */
int binop_type_id(enum ggml_type t);
bool can_use_fwht(const struct ggml_tensor * mm_node, const struct ggml_tensor * src1, const struct ggml_tensor * dst);
enum ggml_status op_fwht_set_rows_q8_0(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * src1, const struct ggml_tensor * idx, struct ggml_tensor * dst, uint32_t n_el, uint32_t n_tok);
enum ggml_status op_mul_mat(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_mul_mat_ex(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * mm_node, struct ggml_tensor * dst, const struct ggml_tensor * bias);
enum ggml_status op_mul_mat_gate_up_glu_t16(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * w_gate, const struct ggml_tensor * w_up, const struct ggml_tensor * b, struct ggml_tensor * dst, uint32_t op_id, bool merged_gate_up);

/* src/spasm_mmi.c */
enum ggml_status op_mul_mat_id(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_mul_mat_id_ex(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * mmid_node, struct ggml_tensor * dst, const struct ggml_tensor * bias, const struct ggml_tensor * scale, bool * out_wscale_folded);
bool spasm_mmi_supports_softcap_act(const struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * mmid_node, const struct ggml_tensor * b_in);
enum ggml_status op_mul_mat_id_softcap(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, const struct ggml_tensor * b_in, float in_scale, float out_scale, uint32_t act_flags);
enum ggml_status op_mul_mat_id_gate_up_swiglu(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * w_gate, const struct ggml_tensor * w_up, const struct ggml_tensor * b, const struct ggml_tensor * ids, struct ggml_tensor * dst, bool merged_gate_up);
struct spasm_kslot * select_mmid_f32_decode_kernel(const struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * as, const struct ggml_tensor * b, const struct ggml_tensor * ids, const struct ggml_tensor * dst);
struct spasm_kslot * select_mmid_wmma32_kernel(const struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * mmid_node, const struct ggml_tensor * as, const struct ggml_tensor * b, const struct ggml_tensor * ids, const struct ggml_tensor * dst, int64_t * out_max_tiles);

/* src/spasm_fa.c */
enum ggml_status op_attn_qkv_prep(struct spasm_ggml_backend_ctx * bctx, const struct spasm_qkv_prep_plan * p);
enum ggml_status op_flash_attn_ext_ex(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, const struct ggml_tensor * fused_tkm, const struct ggml_tensor * fused_gate, struct ggml_tensor * final_dst, bool * used_fused_gate);
enum ggml_status op_flash_attn_ext_gated(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, const struct ggml_tensor * fused_tkm, const struct ggml_tensor * fused_gate, struct ggml_tensor * final_dst);
enum ggml_status op_lightning_indexer_ex(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, const struct ggml_tensor * k_override, const struct ggml_tensor * ids_override);
enum ggml_status op_sigmoid_strided_mul(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * a, const struct ggml_tensor * b, struct ggml_tensor * dst);
uint32_t qkv_fwht_code(int64_t n_rot);

/* src/spasm_ops.c */
bool cpy_is_kv_quant(enum ggml_type t);
bool cpy_is_scalar_float(enum ggml_type t);
enum ggml_status dispatch_cpy_like_3d(struct spasm_ggml_backend_ctx * bctx, struct spasm_kslot * kern, uint64_t base_s, uint64_t base_d, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, uint64_t s_nb0, uint64_t s_nb1, uint64_t s_nb2, uint64_t s_nb3, uint64_t d_nb0, uint64_t d_nb1, uint64_t d_nb2, uint64_t d_nb3);
enum ggml_status dispatch_fa_split_reduce(struct spasm_ggml_backend_ctx * bctx, uint64_t ptr_partials, const struct ggml_tensor * sinks, struct ggml_tensor * dst, uint32_t dv, uint32_t nq, uint32_t hq, uint32_t b, uint32_t n_splits, uint32_t partial_bytes, uint32_t flags, uint32_t qi_off, const struct ggml_tensor * fused_gate, struct ggml_tensor * final_dst, bool * used_fused_gate);
int fa_kv_type_id(enum ggml_type t);
int lightning_indexer_k_type(enum ggml_type t);
enum ggml_status op_acc_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_add_id_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_add_rms_norm_mul(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * add_node, struct ggml_tensor * add_out_node, const struct ggml_tensor * scale_tensor, const struct ggml_tensor * norm_node, const struct ggml_tensor * w, struct ggml_tensor * norm_dst);
enum ggml_status op_arange_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_argmax_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_argsort_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_binary_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, struct spasm_kslot * kern);
enum ggml_status op_clamp_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_col2im_1d(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_concat(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_conv_2d(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_conv_2d_dw(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_conv_3d(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_conv_transpose_1d(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_conv_transpose_2d(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_count_equal_i32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_cpy(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_cross_entropy_loss_back_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_cross_entropy_loss_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_cumsum_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_dflash2_conv_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * hidden, const struct ggml_tensor * dynamic, const struct ggml_tensor * base_side, struct ggml_tensor * dst, uint32_t u0, uint32_t u1);
enum ggml_status op_diag(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_dsv4_hc_comb_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_dsv4_hc_post_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_dsv4_hc_post_f32_ex(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, const struct ggml_tensor * post_override, float post_scale, bool do_sigmoid);
enum ggml_status op_dsv4_hc_pre_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_fill(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_gated_delta_net_ex(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, uint64_t state_out_override);
enum ggml_status op_get_rows(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_get_rows_back(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_gla_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_glu_2d(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, struct spasm_kslot * kern, float alpha_arg, float limit_arg);
enum ggml_status op_glu_ext(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, uint32_t op_id, float alpha_arg, float limit_arg);
enum ggml_status op_glu_q8_1_r35(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, uint32_t op_id);
enum ggml_status op_group_norm_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_hc_read_rms_norm_mul_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * streams, const struct ggml_tensor * hc_w, const struct ggml_tensor * norm_w, struct ggml_tensor * dst, float eps, bool use_tmp_dst);
enum ggml_status op_hc_write_mix_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * streams, const struct ggml_tensor * update, const struct ggml_tensor * mix, const struct ggml_tensor * w, struct ggml_tensor * dst, bool use_tmp_dst, uint32_t mode);
enum ggml_status op_im2col(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_im2col_3d(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_inkling_conv_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * past, const struct ggml_tensor * cur, const struct ggml_tensor * cell, const struct ggml_tensor * w, const struct ggml_tensor * dyn, const struct ggml_tensor * res, struct ggml_tensor * dst, float inv_sqrt, uint32_t head_shift);
enum ggml_status op_inkling_ctrl_apply_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * cur, const struct ggml_tensor * msg, const struct ggml_tensor * gate, const struct ggml_tensor * w_gain, const struct ggml_tensor * w_forget, struct ggml_tensor * dst, bool use_tmp);
enum ggml_status op_inkling_ctrl_down_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * cur, const struct ggml_tensor * msg, const struct ggml_tensor * w, struct ggml_tensor * dst, float eps);
enum ggml_status op_inkling_ctrl_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * cur, const struct ggml_tensor * msg, const struct ggml_tensor * f_raw, const struct ggml_tensor * g_raw, struct ggml_tensor * dst, bool use_tmp);
enum ggml_status op_inkling_mix_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * states, const struct ggml_tensor * queries, struct ggml_tensor * dst, float scale, bool use_tmp, bool layout_dqn);
enum ggml_status op_inkling_rel_bias_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * w, const struct ggml_tensor * r, const struct ggml_tensor * sink, struct ggml_tensor * dst);
enum ggml_status op_l2_norm_clip_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * src, const struct ggml_tensor * w, struct ggml_tensor * dst, float eps, float out_scale);
enum ggml_status op_layernorm_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_logit_softcap_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * src, struct ggml_tensor * dst, float in_scale, float out_scale, uint32_t flags);
enum ggml_status op_mean_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_norm_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, struct spasm_kslot * kern);
enum ggml_status op_norm_f32_ex(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * norm_node, struct ggml_tensor * dst, struct spasm_kslot * kern, float post_scale);
enum ggml_status op_opt_step_adamw_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_opt_step_sgd_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_out_prod(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_pad_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_pad_reflect_1d_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_pool_1d(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_pool_2d(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_repeat(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_repeat_back_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_rms_norm_back_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_rms_norm_mul(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * norm_node, const struct ggml_tensor * w, struct ggml_tensor * dst, float scale);
enum ggml_status op_roll_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_rope(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_rope_ext(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, bool is_back);
enum ggml_status op_rope_fused(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * src0, const struct ggml_tensor * norm_node, const struct ggml_tensor * w, const struct ggml_tensor * rope_node, struct ggml_tensor * dst, const struct ggml_tensor * idx);
enum ggml_status op_rwkv_wkv6_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_rwkv_wkv7_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_scale_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_set(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_set_rows(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_shared_expert_gate_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * cur, const struct ggml_tensor * w, const struct ggml_tensor * shexp, const struct ggml_tensor * moe, struct ggml_tensor * dst, bool use_tmp);
enum ggml_status op_silu_back(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_situ_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * gate, const struct ggml_tensor * up, struct ggml_tensor * dst, float inv_beta, float beta, float inv_lb, float lb);
enum ggml_status op_soft_max(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_soft_max_back_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_solve_tri_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_ssm_conv(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_ssm_conv_ex(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * conv_node, struct ggml_tensor * dst, bool do_silu);
enum ggml_status op_ssm_conv_state_silu_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * past, const struct ggml_tensor * cur, const struct ggml_tensor * w, struct ggml_tensor * state_dst, struct ggml_tensor * dst, uint32_t do_silu);
enum ggml_status op_ssm_conv_prefill_f32(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * past, const struct ggml_tensor * src_q, const struct ggml_tensor * src_k, const struct ggml_tensor * src_v, const struct ggml_tensor * w, struct ggml_tensor * state_dst, struct ggml_tensor * dst, uint32_t do_silu);
enum ggml_status op_ssm_scan_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_sum_all(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_sum_rows_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_swiglu(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_timestep_embedding_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_top_k_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_top_k_mask(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_tri(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
enum ggml_status op_unary_ext(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, uint32_t op_id, float p0, float p1, float p2, float p3);
enum ggml_status op_unary_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst, struct spasm_kslot * kern);
enum ggml_status op_upscale_f32(struct spasm_ggml_backend_ctx * bctx, struct ggml_tensor * dst);
int unary_dtype_code(enum ggml_type t);
int unary_op_to_ext_id(enum ggml_unary_op uop);

/* src/spasm_fusion.c */
enum ggml_status spasm_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph);
void spasm_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * graph, struct ggml_backend_graph_optimize_params * params);

/* Shared weight-type capability predicates (single source of truth for MM / MMI / GET_ROWS) */
static inline bool spasm_is_supported_weight_type(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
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
            return true;
        default:
            return false;
    }
}

static inline bool spasm_weight_k_align_ok(enum ggml_type t, int64_t k) {
    if (!ggml_is_quantized(t)) {
        return true;
    }
    const int64_t blk = ggml_blck_size(t);
    return k > 0 && blk > 0 && (k % blk) == 0;
}

static inline bool spasm_is_ext_quant_weight(enum ggml_type t) {
    if (!spasm_is_supported_weight_type(t)) {
        return false;
    }
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K:
            return false;
        default:
            return true;
    }
}

/* Per-module supports_op predicates (colocated with dispatchers) */
bool spasm_mm_supports_op(const struct ggml_tensor * op);
bool spasm_mmi_supports_op(const struct ggml_tensor * op);
bool spasm_fa_supports_op(const struct ggml_tensor * op);
bool spasm_lightning_indexer_supports_op(const struct ggml_tensor * op);
bool spasm_cpy_supports_op(const struct ggml_tensor * op);
bool spasm_soft_max_supports_op(const struct ggml_tensor * op);
bool spasm_get_rows_supports_op(const struct ggml_tensor * op);
bool spasm_set_rows_supports_op(const struct ggml_tensor * op);
bool spasm_rope_supports_op(const struct ggml_tensor * op);
bool spasm_gdn_supports_op(const struct ggml_tensor * op);

/* src/spasm_supports.c */
bool spasm_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op);

#endif /* GGML_SPASM_INTERNAL_H */
