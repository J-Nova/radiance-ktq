// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_shapes.cpp -- pure host operand shape and i8 lm_head layout hooks for libr4d_gemma4 (ABI 53). */

#include "r4d_args.h"
#include "r4d_lm_row.h"
#include "r4d_plugin.h"

#include <cstring>

namespace {

int set_2d(RadOpdDesc* out, uint32_t dt, int64_t r, int64_t c) {
    if (!out || r <= 0 || c <= 0) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof *out);
    out->dtype    = dt;
    out->rank     = 2;
    out->shape[0] = r;
    out->shape[1] = c;
    return RAD_OK;
}

int set_1d(RadOpdDesc* out, uint32_t dt, int64_t n) {
    if (!out || n <= 0) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof *out);
    out->dtype    = dt;
    out->rank     = 1;
    out->shape[0] = n;
    return RAD_OK;
}

/* Affine i8-per-row-128 encoding check matching stock v2.13.0 libr4d i8_codes(enc, ""). */
bool g4_enc_i8_128(const RadEncoding* e) {
    if (!e || !rad_enc_is(e, "affine")) return false;
    if (std::strncmp(e->transform, "", RAD_ENC_STR) != 0) return false;
    if (e->n_planes != 2) return false;
    if (e->plane[0].dtype != RAD_I8 || e->plane[0].block[1] != 1) return false;
    const int s = rad_enc_find(e, "scale");
    if (s < 0 || e->plane[s].dtype != RAD_BF16 || e->plane[s].kind != RAD_PLANE_TILED ||
        e->plane[s].block[0] != 1 || e->plane[s].block[1] != 128)
        return false;
    return true;
}

const char* g4_enc_role(const RadEncoding* e, const int* sel, int i) {
    return (e && sel && sel[i] >= 0 && sel[i] < e->n_planes) ? e->plane[sel[i]].role : "";
}

bool g4_enc_selects2(const RadEncoding* e, const int* sel, int n,
                     const char* r0, const char* r1) {
    if (n != 2) return false;
    return std::strncmp(g4_enc_role(e, sel, 0), r0, RAD_ENC_STR) == 0 &&
           std::strncmp(g4_enc_role(e, sel, 1), r1, RAD_ENC_STR) == 0;
}

bool g4_dims2(const RadTensor& t, int64_t r, int64_t c) {
    return t.rank == 2 && t.shape[0] == r && t.shape[1] == c;
}

struct LmGeom {
    int64_t N = 0;
    int64_t K = 0;
    int64_t sk = 0;
};

int g4_lm_enc_layout(const RadParam* p, int n_p, int operand,
                     const RadEncoding* enc, const int* sel,
                     const RadTensor* pl, int n, RadLayout* out, LmGeom* gout) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != 1) return RAD_E_UNSUPPORTED;
    const int64_t N = rad_param_geti(p, n_p, "n_vocab", 0);
    const int64_t K = rad_param_geti(p, n_p, "n_embd", 0);
    if (N <= 0 || K <= 0 || (K % 128) != 0) return RAD_E_SHAPE;
    if (!g4_enc_i8_128(enc)) return RAD_E_DTYPE;
    if (!g4_enc_selects2(enc, sel, n, "codes", "scale")) return RAD_E_SHAPE;
    const int64_t sk = K / 128;
    if (!g4_dims2(pl[0], N, K) || !g4_dims2(pl[1], N, sk)) return RAD_E_SHAPE;

    const int64_t stride = g4_lm::lm_row_bytes(K);
    std::memset(out, 0, sizeof *out);
    out->tag      = "r4d.i8lm.r128";
    out->dtype    = RAD_I8;
    out->rank     = 2;
    out->shape[0] = N;
    out->shape[1] = stride;
    out->align    = 16;
    out->bytes    = N * stride;
    if (gout) {
        gout->N  = N;
        gout->K  = K;
        gout->sk = sk;
    }
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_shape_g4_ar_sandwich_rmsnorm(const RadParam* p, int n_p,
                                                int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n = rad_param_geti(p, n_p, "n", 0);
    if (M < 1 || n < 16 || (n & 15) != 0) return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, n);  /* x */
        case 1: return set_2d(out, RAD_BF16, M, n);  /* residual */
        case 2: return set_1d(out, RAD_F32,  n);     /* w */
        case 3: return set_2d(out, RAD_BF16, M, n);  /* y */
        case 4: return set_1d(out, RAD_F32,  n);     /* w_post */
        case 5: return set_1d(out, RAD_F32,  1);     /* scalar */
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_g4_ar_sandwich_rmsnorm_rot(const RadParam* p, int n_p,
                                                    int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M      = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n      = rad_param_geti(p, n_p, "n", 0);
    const int64_t planes = rad_param_geti(p, n_p, "planes", 0);
    if (M < 1 || n < 128 || (n & 127) != 0 || planes < 1 || planes > 4) return RAD_E_SHAPE;
    switch (operand) {
        case 0:  return set_2d(out, RAD_BF16, M, n);          /* x */
        case 1:  return set_2d(out, RAD_BF16, M, n);          /* residual */
        case 2:  return set_1d(out, RAD_F32,  n);             /* w */
        case 3:
        case 4:
        case 5:
        case 6:  return set_2d(out, RAD_F16,  1, n);          /* s0..s3 */
        case 7:  return set_2d(out, RAD_F16,  M, planes * n); /* aq_out */
        case 8:  return set_2d(out, RAD_BF16, M, n);          /* y (optional) */
        case 9:  return set_1d(out, RAD_F32,  n);             /* w_post */
        case 10: return set_1d(out, RAD_F32,  1);             /* scalar */
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_g4_sandwich_rmsnorm(const RadParam* p, int n_p,
                                             int operand, RadOpdDesc* out) {
    return r4d_shape_g4_ar_sandwich_rmsnorm(p, n_p, operand, out);
}

extern "C" int r4d_shape_g4_rmsnorm_quant_i8(const RadParam* p, int n_p,
                                             int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n = rad_param_geti(p, n_p, "n", 0);
    if (M < 1 || n < 16 || (n & 15) != 0) return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, n);  /* x */
        case 1: return set_2d(out, RAD_BF16, M, n);  /* residual */
        case 2: return set_1d(out, RAD_F32,  n);     /* w */
        case 3: return set_2d(out, RAD_I8,   M, n);  /* q */
        case 4: return set_1d(out, RAD_F32,  M);     /* scale */
        case 5: return set_2d(out, RAD_BF16, M, n);  /* out_bf16 */
        case 6: return set_1d(out, RAD_F32,  n);     /* w_post */
        case 7: return set_1d(out, RAD_F32,  1);     /* scalar */
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_g4_ar_rmsnorm_quant_i8(const RadParam* p, int n_p,
                                                int operand, RadOpdDesc* out) {
    return r4d_shape_g4_rmsnorm_quant_i8(p, n_p, operand, out);
}

extern "C" int r4d_shape_g4_logits_gemm(const RadParam* p, int n_p,
                                        int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M       = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n_vocab = rad_param_geti(p, n_p, "n_vocab", 0);
    const int64_t n_embd  = rad_param_geti(p, n_p, "n_embd", 0);
    if (M < 1 || n_vocab < 1 || n_embd < 128 || (n_embd % 128) != 0) return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, n_embd);
        case 1: return set_2d(out, RAD_I8,   n_vocab, n_embd);
        case 2: return set_2d(out, RAD_F32,  M, n_vocab);
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_g4_logits_gemm_bf16(const RadParam* p, int n_p,
                                             int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M       = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n_vocab = rad_param_geti(p, n_p, "n_vocab", 0);
    const int64_t n_embd  = rad_param_geti(p, n_p, "n_embd", 0);
    if (M < 1 || n_vocab < 8 || (n_vocab % 8) != 0 || n_embd < 128 || (n_embd % 128) != 0)
        return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, n_embd);
        case 1: return set_2d(out, RAD_BF16, n_vocab, n_embd);
        case 2: return set_2d(out, RAD_F32,  M, n_vocab);
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_g4_gemm_bf16(const RadParam* p, int n_p,
                                      int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t N = rad_param_geti(p, n_p, "N", 0);
    const int64_t K = rad_param_geti(p, n_p, "K", 0);
    if (M < 1 || N < 8 || (N % 8) != 0 || K < 128 || (K % 128) != 0) return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, K);
        case 1: return set_2d(out, RAD_BF16, N, K);
        case 2: return set_2d(out, RAD_BF16, M, N);
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_g4_gelu_mul_bf16(const RadParam* p, int n_p,
                                          int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n = rad_param_geti(p, n_p, "n", 0);
    if (M < 1 || n < 1) return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, 2 * n);
        case 1: return set_2d(out, RAD_BF16, M, n);
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_g4_cast_bf16(const RadParam* p, int n_p,
                                      int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t n = rad_param_geti(p, n_p, "n", 0);
    if (M < 1 || n < 1) return RAD_E_SHAPE;
    if (operand == 0 || operand == 1) return set_2d(out, RAD_BF16, M, n);
    return RAD_E_INVAL;
}

extern "C" int r4d_shape_g4_q_norm_rope(const RadParam* p, int n_p,
                                        int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M  = rad_param_getdim(p, n_p, "M", 0);
    const int64_t hd = rad_param_geti(p, n_p, "head_dim", 0);
    const int64_t nh = rad_param_geti(p, n_p, "n_head", 0);
    if (M < 1 || (hd != 128 && hd != 256 && hd != 512) || nh < 1) return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, nh * hd);  /* q */
        case 1: return set_1d(out, RAD_I32,  M);           /* positions */
        case 2: return set_1d(out, RAD_F32,  hd);          /* q_w */
        default: return RAD_E_INVAL;
    }
}

extern "C" int r4d_shape_g4_rope_table(const RadParam* p, int n_p,
                                       int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M   = rad_param_getdim(p, n_p, "M", 0);
    const int64_t hd  = rad_param_geti(p, n_p, "head_dim", 0);
    const int64_t rot = rad_param_geti(p, n_p, "rotary_dim", hd);
    if (M < 1 || hd < 128 || hd > 512 || (hd % 128) != 0 || rot <= 0 || rot > hd || (rot & 1))
        return RAD_E_SHAPE;
    switch (operand) {
        case 0: return set_1d(out, RAD_I32, M);        /* positions */
        case 1: return set_2d(out, RAD_F32, M, rot);   /* cos_sin [M, 2 * nfreq] */
        default: return RAD_E_INVAL;
    }
}

namespace {

int shape_g4_qkv_common(const RadParam* p, int n_p, int operand, RadOpdDesc* out, bool fast_cs) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t M   = rad_param_getdim(p, n_p, "M", 0);
    const int64_t hd  = rad_param_geti(p, n_p, "head_dim", 0);
    const int64_t nq  = rad_param_geti(p, n_p, "n_head", 0);
    const int64_t nkv = rad_param_geti(p, n_p, "n_head_kv", 0);
    const int64_t bs  = rad_param_geti(p, n_p, "block_size", 16);
    const int64_t rot = rad_param_geti(p, n_p, "rotary_dim", hd);
    const char*   kvd = r4d_pgets(p, n_p, "kv_dtype");
    if (M < 1 || (hd != 256 && hd != 512) || nq < 0 || nkv < 1 || bs < 1 ||
        rot < 0 || rot > hd || (rot & 1) || !kvd)
        return RAD_E_SHAPE;
    const uint32_t kvdt = rad_dtype_parse(kvd);
    if (kvdt != RAD_BF16 && kvdt != RAD_I8) return RAD_E_DTYPE;
    switch (operand) {
        case 0: return set_2d(out, RAD_BF16, M, (nq > 0 ? nq : 1) * hd); /* q */
        case 1: return set_2d(out, RAD_BF16, M, nkv * hd);               /* k */
        case 2: return set_2d(out, RAD_BF16, M, nkv * hd);               /* v */
        case 3:
            if (fast_cs) return set_2d(out, RAD_F32, M, rot > 0 ? rot : 2); /* cos_sin */
            return set_1d(out, RAD_I32, M);                                 /* positions */
        case 4: return set_1d(out, RAD_BF16, hd);                        /* q_w */
        case 5: return set_1d(out, RAD_BF16, hd);                        /* k_w */
        case 6: return set_1d(out, RAD_I32,  M);                         /* slot_mapping */
        case 7: {                                                        /* kv_cache */
            std::memset(out, 0, sizeof *out);
            out->dtype    = kvdt;
            out->rank     = 4;
            out->shape[0] = (M + bs - 1) / bs;
            out->shape[1] = nkv;
            out->shape[2] = bs;
            out->shape[3] = (kvdt == RAD_I8) ? (2 * hd + 4) : (2 * hd);
            return RAD_OK;
        }
        default: return RAD_E_INVAL;
    }
}

}  /* namespace */

extern "C" int r4d_shape_g4_qkv_norm_rope_kv(const RadParam* p, int n_p,
                                             int operand, RadOpdDesc* out) {
    return shape_g4_qkv_common(p, n_p, operand, out, true);
}

extern "C" int r4d_shape_g4_qkv_norm_rope_kv_store(const RadParam* p, int n_p,
                                                   int operand, RadOpdDesc* out) {
    return shape_g4_qkv_common(p, n_p, operand, out, false);
}

namespace {

int shape_g4_attn_common(const RadParam* p, int n_p,
                         int operand, RadOpdDesc* out, bool tree) {
    if (!p || !out) return RAD_E_INVAL;
    const int64_t ql  = rad_param_getdim(p, n_p, "q_len", 1);
    const int64_t hd  = rad_param_geti(p, n_p, "head_dim", 0);
    const int64_t gqa = rad_param_geti(p, n_p, "gqa", 0);
    const int64_t bs  = rad_param_geti(p, n_p, "block_size", 16);
    const int64_t nh  = rad_param_geti(p, n_p, "n_head", gqa);
    const int64_t ns  = rad_param_geti(p, n_p, "max_seqs", 1);
    const int64_t ctx = rad_param_geti(p, n_p, "max_ctx", ql > bs ? ql : bs);
    const char*   kvd = r4d_pgets(p, n_p, "kv_dtype");
    if (ql < 1 || (hd != 256 && hd != 512) || gqa < 1 || bs != 16 || nh < gqa ||
        (nh % gqa) != 0 || ns < 1 || ctx < 1 || !kvd)
        return RAD_E_SHAPE;
    const uint32_t kvdt = rad_dtype_parse(kvd);
    if (kvdt != RAD_BF16 && kvdt != RAD_I8) return RAD_E_DTYPE;

    const int64_t kvh  = nh / gqa;
    const int64_t rows = ns * ql;
    const int64_t nblk = (ctx + bs - 1) / bs;

    if (operand == 0 || operand == 7) return set_2d(out, RAD_BF16, rows, nh * hd);
    if (operand == 1) {
        std::memset(out, 0, sizeof *out);
        out->dtype    = kvdt;
        out->rank     = 4;
        out->shape[0] = ns * nblk;
        out->shape[1] = kvh;
        out->shape[2] = bs;
        out->shape[3] = (kvdt == RAD_I8) ? (2 * hd + 4) : (2 * hd);
        return RAD_OK;
    }
    if (operand == 2) return set_2d(out, RAD_I32, ns, nblk);
    if (operand == 3) return set_1d(out, RAD_I32, ns);
    if (operand == 4 || operand == 5) return RAD_E_UNSUPPORTED;
    if (operand == 6) return set_1d(out, RAD_I32, ns + 1);
    if (tree && operand == 8) return set_1d(out, RAD_I32, rows);
    return RAD_E_INVAL;
}

}  /* namespace */

extern "C" int r4d_shape_g4_attn_paged(const RadParam* p, int n_p,
                                       int operand, RadOpdDesc* out) {
    return shape_g4_attn_common(p, n_p, operand, out, false);
}

extern "C" int r4d_shape_g4_attn_paged_tree(const RadParam* p, int n_p,
                                            int operand, RadOpdDesc* out) {
    return shape_g4_attn_common(p, n_p, operand, out, true);
}

extern "C" int r4d_shape_g4_attn_paged_rot(const RadParam* p, int n_p,
                                           int operand, RadOpdDesc* out) {
    if (!p || !out) return RAD_E_INVAL;
    if (operand == 8 || operand == 9) {
        const int64_t ql  = rad_param_getdim(p, n_p, "q_len", 1);
        const int64_t hd  = rad_param_geti(p, n_p, "head_dim", 0);
        const int64_t gqa = rad_param_geti(p, n_p, "gqa", 0);
        const int64_t bs  = rad_param_geti(p, n_p, "block_size", 16);
        const int64_t nh  = rad_param_geti(p, n_p, "n_head", gqa);
        const int64_t ns  = rad_param_geti(p, n_p, "max_seqs", 1);
        if (ql < 1 || (hd != 256 && hd != 512) || gqa < 1 || bs != 16 || nh < gqa ||
            (nh % gqa) != 0 || ns < 1)
            return RAD_E_SHAPE;
        if (operand == 8) return set_2d(out, RAD_F16, 1, nh * hd);
        return set_2d(out, RAD_F16, ns * ql, nh * hd);
    }
    return shape_g4_attn_common(p, n_p, operand, out, false);
}

/* ===================================================================== i8 lm_head layout hooks */

extern "C" int r4d_rad_g4_layout_i8_logits(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* planes, int n_sel, RadLayout* out) {
    return g4_lm_enc_layout(p, n_p, operand, enc, sel, planes, n_sel, out, nullptr);
}

extern "C" int r4d_rad_g4_relayout_i8_logits(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const RadTensor* planes, int n_sel,
                                             void* dst, int64_t dst_bytes) {
    RadLayout L{};
    LmGeom g{};
    const int rc = g4_lm_enc_layout(p, n_p, operand, enc, sel, planes, n_sel, &L, &g);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !dst || !planes[0].data || !planes[1].data) return RAD_E_SHAPE;

    const int64_t stride = g4_lm::lm_row_bytes(g.K);
    const int64_t used   = g.K + 2 * g.sk;
    const uint8_t* codes = (const uint8_t*)planes[0].data;
    const uint16_t* sc   = (const uint16_t*)planes[1].data;
    uint8_t* d           = (uint8_t*)dst;
    for (int64_t r = 0; r < g.N; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, codes + r * g.K, (size_t)g.K);
        std::memcpy(row + g.K, sc + r * g.sk, (size_t)(2 * g.sk));
        if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
    }
    if (dst_bytes > g.N * stride)
        std::memset(d + g.N * stride, 0, (size_t)(dst_bytes - g.N * stride));
    return RAD_OK;
}

extern "C" int r4d_rad_g4_unrelayout_i8_logits(const RadParam* p, int n_p, int operand,
                                               const RadEncoding* enc, const int* sel,
                                               const void* src, int64_t src_bytes,
                                               const RadTensor* planes, int n_sel) {
    RadLayout L{};
    LmGeom g{};
    const int rc = g4_lm_enc_layout(p, n_p, operand, enc, sel, planes, n_sel, &L, &g);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !src || !planes[0].data || !planes[1].data) return RAD_E_SHAPE;

    const int64_t stride = g4_lm::lm_row_bytes(g.K);
    const uint8_t* s     = (const uint8_t*)src;
    uint8_t* codes       = (uint8_t*)planes[0].data;
    uint16_t* sc         = (uint16_t*)planes[1].data;
    for (int64_t r = 0; r < g.N; ++r) {
        std::memcpy(codes + r * g.K, s + r * stride, (size_t)g.K);
        std::memcpy(sc + r * g.sk, s + r * stride + g.K, (size_t)(2 * g.sk));
    }
    return RAD_OK;
}

namespace {

int g4_suh_check(int64_t expected_k, const RadEncoding* enc, const int* sel,
                 const RadTensor* planes, int n_sel, int64_t* out_bytes) {
    if (!enc || n_sel != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= (int)enc->n_planes)
        return RAD_E_UNSUPPORTED;
    const char* role = enc->plane[sel[0]].role;
    const bool is_suh = (std::strcmp(role, "suh") == 0 || std::strcmp(role, "suh.1") == 0);
    if (!is_suh) {
        if (rad_enc_is(enc, "plain") && planes[0].dtype == RAD_F16) return RAD_E_UNSUPPORTED;
        return RAD_E_DTYPE;
    }
    if (planes[0].dtype != RAD_F16 || planes[0].rank != 2) return RAD_E_DTYPE;
    const int64_t numel = planes[0].shape[0] * planes[0].shape[1];
    if (numel < 128 || (numel & 127) != 0) return RAD_E_SHAPE;
    if (expected_k > 0 && numel != expected_k) return RAD_E_SHAPE;
    if (out_bytes) *out_bytes = numel * 2;
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_g4_layout_suh(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel,
                                     const RadTensor* planes, int n_sel, RadLayout* out) {
    if (operand < 3 || operand > 6) return RAD_E_UNSUPPORTED;
    int64_t bytes = 0;
    const int rc = g4_suh_check(rad_param_geti(p, n_p, "n", 0), enc, sel, planes, n_sel, &bytes);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof *out);
    out->rank     = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align    = 256;
    out->tag      = "ktqi.f16.vec";
    out->dtype    = RAD_F16;
    out->bytes    = bytes;
    return RAD_OK;
}

extern "C" int r4d_rad_g4_relayout_suh(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* planes, int n_sel,
                                       void* dst, int64_t dst_bytes) {
    if (operand < 3 || operand > 6) return RAD_E_UNSUPPORTED;
    int64_t bytes = 0;
    const int rc = g4_suh_check(rad_param_geti(p, n_p, "n", 0), enc, sel, planes, n_sel, &bytes);
    if (rc != RAD_OK) return rc;
    if (!dst || !planes[0].data || dst_bytes < bytes) return RAD_E_INVAL;
    std::memcpy(dst, planes[0].data, (size_t)bytes);
    return RAD_OK;
}

extern "C" int r4d_rad_g4_unrelayout_suh(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const void* src, int64_t src_bytes,
                                         const RadTensor* planes, int n_sel) {
    if (operand < 3 || operand > 6) return RAD_E_UNSUPPORTED;
    int64_t bytes = 0;
    const int rc = g4_suh_check(rad_param_geti(p, n_p, "n", 0), enc, sel, planes, n_sel, &bytes);
    if (rc != RAD_OK) return rc;
    if (!src || !planes[0].data || src_bytes < bytes) return RAD_E_INVAL;
    std::memcpy(planes[0].data, src, (size_t)bytes);
    return RAD_OK;
}

namespace {

int64_t g4_attn_suh_expected_k(const RadParam* p, int n_p) {
    const int64_t hd  = rad_param_geti(p, n_p, "head_dim", 0);
    const int64_t gqa = rad_param_geti(p, n_p, "gqa", 0);
    const int64_t nh  = rad_param_geti(p, n_p, "n_head", gqa);
    return (hd > 0 && nh > 0) ? (nh * hd) : 0;
}

}  /* namespace */

extern "C" int r4d_rad_g4_layout_attn_suh(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* planes, int n_sel, RadLayout* out) {
    if (operand != 8) return RAD_E_UNSUPPORTED;
    int64_t bytes = 0;
    const int rc = g4_suh_check(g4_attn_suh_expected_k(p, n_p), enc, sel, planes, n_sel, &bytes);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof *out);
    out->rank     = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align    = 256;
    out->tag      = "ktqi.f16.vec";
    out->dtype    = RAD_F16;
    out->bytes    = bytes;
    return RAD_OK;
}

extern "C" int r4d_rad_g4_relayout_attn_suh(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const RadTensor* planes, int n_sel,
                                            void* dst, int64_t dst_bytes) {
    if (operand != 8) return RAD_E_UNSUPPORTED;
    int64_t bytes = 0;
    const int rc = g4_suh_check(g4_attn_suh_expected_k(p, n_p), enc, sel, planes, n_sel, &bytes);
    if (rc != RAD_OK) return rc;
    if (!dst || !planes[0].data || dst_bytes < bytes) return RAD_E_INVAL;
    std::memcpy(dst, planes[0].data, (size_t)bytes);
    return RAD_OK;
}

extern "C" int r4d_rad_g4_unrelayout_attn_suh(const RadParam* p, int n_p, int operand,
                                              const RadEncoding* enc, const int* sel,
                                              const void* src, int64_t src_bytes,
                                              const RadTensor* planes, int n_sel) {
    if (operand != 8) return RAD_E_UNSUPPORTED;
    int64_t bytes = 0;
    const int rc = g4_suh_check(g4_attn_suh_expected_k(p, n_p), enc, sel, planes, n_sel, &bytes);
    if (rc != RAD_OK) return rc;
    if (!src || !planes[0].data || src_bytes < bytes) return RAD_E_INVAL;
    std::memcpy(planes[0].data, src, (size_t)bytes);
    return RAD_OK;
}
