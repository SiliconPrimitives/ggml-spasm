#include "spasm_internal.h"

bool spasm_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT:
            return spasm_mm_supports_op(op);

        case GGML_OP_MUL_MAT_ID:
            return spasm_mmi_supports_op(op);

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
        case GGML_OP_DUP:
            return spasm_cpy_supports_op(op);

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

        case GGML_OP_SOFT_MAX:
            return spasm_soft_max_supports_op(op);

        case GGML_OP_GET_ROWS:
            return spasm_get_rows_supports_op(op);

        case GGML_OP_SET_ROWS:
            return spasm_set_rows_supports_op(op);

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
        case GGML_OP_ROPE:
            return spasm_rope_supports_op(op);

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

        case GGML_OP_LIGHTNING_INDEXER:
            return spasm_lightning_indexer_supports_op(op);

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

        case GGML_OP_GATED_DELTA_NET:
            return spasm_gdn_supports_op(op);

        case GGML_OP_FLASH_ATTN_EXT:
            return spasm_fa_supports_op(op);

        default:
            return false;
    }
}

