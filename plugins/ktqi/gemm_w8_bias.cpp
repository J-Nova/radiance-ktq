// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance (libref/ref_gemm.cpp, libr4d/r4d_vit_bf16.hip), modified for an int8 weight.
/* gemm_w8_bias.cpp -- the ktq_gemm_nt_w8_bias schema, shape and layout hooks, operand reader and host row
 * (gemm_w8_bias.h). */
#include "gemm_w8_bias.h"
#include "rad_encoding.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace {

const RadParamSpec kParams[] = {
    { "M",     RAD_P_INT, RAD_REQUIRED, 0 },
    { "N",     RAD_P_INT, RAD_REQUIRED, 0 },
    { "K",     RAD_P_INT, RAD_REQUIRED, 0 },
    { "group", RAD_P_INT, RAD_REQUIRED, 0 },
    { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },
    { "act",   RAD_P_STR, RAD_OPTIONAL, 0 },
};

const RadOperandSpec kOperands[] = {
    { "a",       RAD_OPD_IN,     0 },
    { "w",       RAD_OPD_WEIGHT, 0 },
    { "w_scale", RAD_OPD_WEIGHT, 0 },
    { "bias",    RAD_OPD_WEIGHT, 0 },
    { "res",     RAD_OPD_IN,     1 },
    { "y",       RAD_OPD_OUT,    0 },
};

const RadOpSchema kSchema = {
    KTQ_GEMM_W8_BIAS_OP, kParams, 6, kOperands, GW8_N_OPD,
    "gemm_nt_bias over an int8 weight (weight-only int8): w[n, k] = bf16(code[n, k] * scale[n, k / group]) "
    "(group 0: one scale a row), then y = res + act(a @ w^T + bias) with gemm_nt_bias's f32 accumulation and its "
    "three RNE roundings (the biased product, the activation, the residual). bf16 a, res and y; bf16 or f32 bias.",
};

struct Geom {
    int64_t N, K, group, G;
};

int geom(const RadParam* p, int n_p, Geom* g) {
    g->N = rad_param_geti(p, n_p, "N", 0);
    g->K = rad_param_geti(p, n_p, "K", 0);
    const int64_t grp = rad_param_geti(p, n_p, "group", -1);
    const char* dt = rad_param_gets(p, n_p, "dtype", "");
    if (g->N <= 0 || g->K <= 0 || g->K % 16 || grp < 0 || (grp > 0 && grp % 32) || std::strcmp(dt, "bf16"))
        return RAD_E_SHAPE;
    g->group = grp == 0 ? g->K : grp;
    g->G = (g->K + g->group - 1) / g->group;
    return RAD_OK;
}

inline float bf16f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32bf16(float f) {   /* round to nearest even, as libr4d's store (no NaN case) */
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float act_f(int act, float x) {
    switch (act) {
    case 1: return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));
    case 2: return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    case 3: return x < 0.0f ? 0.2f * x : x;
    case 4: return x * std::tanh(x > 20.0f ? x : std::log1p(std::exp(x)));
    case 5: return 1.0f / (1.0f + std::exp(-x));
    case 6: return x < 0.0f ? 0.01f * x : x;
    default: return x;
    }
}

/* A row-major [rows, n] operand's row pitch, or -1: rank 2 (or more, the leading dims flattened) with a unit inner
 * stride. */
int64_t pitch(const RadTensor* t, int64_t n, int64_t* rows) {
    if (!t || t->rank < 1 || t->stride[t->rank - 1] != 1 || t->shape[t->rank - 1] != n) return -1;
    if (t->rank == 1) { *rows = 1; return n; }
    int64_t r = 1;
    for (uint32_t i = 0; i + 1 < t->rank; ++i) r *= t->shape[i];
    for (uint32_t i = 0; i + 2 < t->rank; ++i)
        if (t->stride[i] != t->stride[i + 1] * t->shape[i + 1]) return -1;
    *rows = r;
    return t->stride[t->rank - 2];
}

}  /* namespace */

extern "C" {

const RadOpSchema* gemm_w8_bias_schema(void) { return &kSchema; }

int gemm_w8_bias_act_code(const char* s) {
    if (!s || !*s || !std::strcmp(s, "none")) return 0;
    if (!std::strcmp(s, "gelu")) return 1;
    if (!std::strcmp(s, "gelu_tanh")) return 2;
    if (!std::strcmp(s, "lrelu")) return 3;
    if (!std::strcmp(s, "mish")) return 4;
    if (!std::strcmp(s, "sigmoid")) return 5;
    if (!std::strcmp(s, "lrelu001")) return 6;
    return -1;
}

int gemm_w8_bias_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    Geom g;
    if (!out || geom(p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    if (M <= 0) return RAD_E_UNSUPPORTED;
    RadOpdDesc d{};
    d.idx_const = -1;
    d.fill = RAD_FILL_NORMAL;
    d.rank = 2;
    d.dtype = RAD_BF16;
    switch (operand) {
    case GW8_A:    d.shape[0] = M; d.shape[1] = g.K; break;
    case GW8_W:    d.dtype = RAD_I8; d.shape[0] = g.N; d.shape[1] = g.K; d.fill = RAD_FILL_INDEX; d.idx_max = 127; break;
    case GW8_WS:   d.shape[0] = g.N; d.shape[1] = g.G; break;
    case GW8_BIAS: d.rank = 1; d.shape[0] = g.N; break;
    case GW8_RES:
    case GW8_Y:    d.shape[0] = M; d.shape[1] = g.N; break;
    default: return RAD_E_SHAPE;
    }
    *out = d;
    return RAD_OK;
}

/* Every plane is read where it lies; the hook only checks the weight's encoding is the one the row decodes: affine,
 * codes i8 [1 x 1], a bf16 scale per [1 x 0] (group 0) or [1 x group], nothing else; and that each operand takes its
 * own plane. The bias is a plain weight, read as stored. */
int gemm_w8_bias_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                        const RadTensor* planes, int n_planes, RadLayout* out) {
    (void)planes; (void)out;
    Geom g;
    if (geom(p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    if (operand != GW8_W && operand != GW8_WS) return RAD_E_UNSUPPORTED;
    if (!enc || !sel || n_planes != 1 || !rad_enc_is(enc, "affine") || enc->n_planes != 2 || enc->transform[0])
        return RAD_E_DTYPE;
    const int ic = rad_enc_find(enc, "codes"), is = rad_enc_find(enc, "scale");
    if (ic < 0 || is < 0) return RAD_E_DTYPE;
    const RadEncPlane &c = enc->plane[ic], &s = enc->plane[is];
    const int64_t grp = rad_param_geti(p, n_p, "group", -1);
    if (c.dtype != RAD_I8 || c.kind != RAD_PLANE_TILED || c.block[0] != 1 || c.block[1] != 1) return RAD_E_DTYPE;
    if (s.dtype != RAD_BF16 || s.kind != RAD_PLANE_TILED || s.block[0] != 1 || s.block[1] != grp) return RAD_E_DTYPE;
    if (sel[0] != (operand == GW8_W ? ic : is)) return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;   /* as stored */
}

int gemm_w8_bias_args(const RadArgs* a, GemmW8BiasCall* o) {
    if (!a || !o || !a->t || a->n_t != GW8_N_OPD) return RAD_E_INVAL;
    Geom g;
    if (geom(a->p, a->n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    const int act = gemm_w8_bias_act_code(rad_param_gets(a->p, a->n_p, "act", "none"));
    if (act < 0) return RAD_E_SCHEMA;
    const RadTensor* A = rad_arg_in(a, GW8_A);
    const RadTensor* W = rad_arg_in(a, GW8_W);
    const RadTensor* S = rad_arg_in(a, GW8_WS);
    const RadTensor* B = rad_arg_in(a, GW8_BIAS);
    const RadTensor* R = rad_arg_in(a, GW8_RES);
    const RadTensor* Y = rad_arg_in(a, GW8_Y);
    if (!A || !W || !S || !B || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || W->dtype != RAD_I8 || S->dtype != RAD_BF16 || Y->dtype != RAD_BF16 ||
        (B->dtype != RAD_BF16 && B->dtype != RAD_F32) || (R && R->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(W) || !rad_tensor_is_contiguous(S) || !rad_tensor_is_contiguous(B))
        return RAD_E_STRIDE;
    if (rad_tensor_numel(W) != g.N * g.K || rad_tensor_numel(S) != g.N * g.G || rad_tensor_numel(B) < g.N)
        return RAD_E_SHAPE;
    int64_t M = 0, Ma = 0, Mr = 0;
    const int64_t ldc = pitch(Y, g.N, &M);
    const int64_t lda = pitch(A, g.K, &Ma);
    const int64_t ldr = R ? pitch(R, g.N, &Mr) : 0;
    if (ldc < 0 || lda < 0 || ldr < 0) return RAD_E_STRIDE;
    if (M < 0 || Ma < M || (R && Mr < M)) return RAD_E_SHAPE;
    o->a = (const uint16_t*)A->data;
    o->w = (const int8_t*)W->data;
    o->ws = (const uint16_t*)S->data;
    o->bias = B->data;
    o->res = R ? (const uint16_t*)R->data : nullptr;
    o->y = (uint16_t*)Y->data;
    o->lda = lda;
    o->ldr = ldr;
    o->ldc = ldc;
    o->M = M;
    o->N = g.N;
    o->K = g.K;
    o->group = g.group;
    o->n_groups = g.G;
    o->act = act;
    o->bias_f32 = B->dtype == RAD_F32;
    o->scratch = a->scratch;
    o->scratch_bytes = a->scratch_bytes;
    return RAD_OK;
}

/* The decoded weight for the large tile, at the band's largest M. */
int64_t gemm_w8_bias_scratch(const RadArgs* a) {
    Geom g;
    if (!a || geom(a->p, a->n_p, &g) != RAD_OK) return 0;
    const int64_t M = rad_args_geti_or(a, "M", 0);
    return gemm_w8_bias_big(M, g.N) ? (g.N * g.K * 2 + 255) / 256 * 256 : 0;
}

/* The host row: the weight decoded as the header says, then gemm_nt_bias as libref computes it (k ascending, f32). */
int gemm_w8_bias_host_launch(const RadArgs* a, RadStream s) {
    (void)s;
    GemmW8BiasCall c;
    std::memset(&c, 0, sizeof c);
    const int rc = gemm_w8_bias_args(a, &c);
    if (rc != RAD_OK) return rc;
    std::vector<float> w((size_t)c.K);
    std::vector<float> acc((size_t)c.M);
    for (int64_t n = 0; n < c.N; ++n) {
        for (int64_t k = 0; k < c.K; ++k)
            w[(size_t)k] = bf16f(f32bf16((float)c.w[n * c.K + k] * bf16f(c.ws[n * c.n_groups + k / c.group])));
        const float bv = c.bias_f32 ? ((const float*)c.bias)[n] : bf16f(((const uint16_t*)c.bias)[n]);
        for (int64_t m = 0; m < c.M; ++m) {
            const uint16_t* ar = c.a + m * c.lda;
            float sum = 0.0f;
            for (int64_t k = 0; k < c.K; ++k) sum += bf16f(ar[k]) * w[(size_t)k];
            acc[(size_t)m] = sum;
        }
        for (int64_t m = 0; m < c.M; ++m) {
            uint16_t t = f32bf16(acc[(size_t)m] + bv);
            if (c.act) t = f32bf16(act_f(c.act, bf16f(t)));
            if (c.res) t = f32bf16(bf16f(c.res[m * c.ldr + n]) + bf16f(t));
            c.y[m * c.ldc + n] = t;
        }
    }
    return RAD_OK;
}

}  /* extern "C" */
