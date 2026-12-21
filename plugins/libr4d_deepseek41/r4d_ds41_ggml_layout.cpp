// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ds41_ggml_layout.cpp (v2.10.1), modified for KTQ.
/* r4d_ds41_ggml_layout.cpp -- Q8_0 weight layout hook for gemm_nt_ggml_pair (operands 1 and 2).
 * Uses the exact "ggml_q8_0" tag and native block packing so paired weights share storage with
 * stock libr4d's gemm_nt_ggml. Pure host C++. */
#include "r4d_plugin.h"

#include "../deepseek41_ktq/ggml/lq_ggml_planes.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

const lq::ggml::PlaneKind* gg_kind_named(const char* s) {
    if (!s || std::strcmp(s, "q8_0") != 0) return nullptr;
    for (uint32_t t = 0; t < 64; ++t) {
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(t);
        if (k && !std::strcmp(k->name, s) && lq::ggml::pack_of(t)) return k;
    }
    return nullptr;
}

const lq::ggml::PlaneKind* gg_kind_of(const RadParam* p, int n_p) {
    const RadParam* t = rad_param_find(p, n_p, "type");
    return gg_kind_named(t && t->kind == RAD_P_STR ? t->sval : nullptr);
}

int64_t gg_pint(const RadParam* p, int n_p, const char* key) {
    const RadParam* q = rad_param_find(p, n_p, key);
    if (!q) return 0;
    if (q->kind == RAD_P_RANGE) return (int64_t)q->ihi;
    return q->kind == RAD_P_INT ? (int64_t)q->ival : 0;
}

int gg_check(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
             int n_planes, const lq::ggml::PlaneKind** out) {
    const lq::ggml::PlaneKind* k = gg_kind_of(p, n_p);
    if ((operand != 1 && operand != 2) || !k || !enc || !sel) return RAD_E_DTYPE;
    const RadEncoding want = lq::ggml::encoding_of(k->type);
    if (!rad_enc_equal(enc, &want) || n_planes != want.n_planes) return RAD_E_DTYPE;
    for (int i = 0; i < n_planes; ++i)
        if (sel[i] != i) return RAD_E_SHAPE;
    *out = k;
    return RAD_OK;
}

uint8_t* gg_plane_row(const RadEncoding* enc, const RadTensor* planes, int i, int64_t r) {
    const RadEncPlane& pl = enc->plane[i];
    if (pl.kind == RAD_PLANE_TABLE || (pl.block[0] == 0 && pl.block[1] == 0)) return nullptr;
    const int64_t cols = planes[i].rank >= 2 ? planes[i].shape[1] : 0;
    return (uint8_t*)planes[i].data + r * rad_enc_row_bytes(pl.dtype, cols);
}

int64_t gg_rows(const RadTensor* planes) { return planes[0].rank >= 1 ? planes[0].shape[0] : 0; }

}  // namespace

extern "C" int r4d_ds41_ggml_pair_layout(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* planes, int n_planes, RadLayout* out) {
    if (n_planes <= 1) return RAD_E_UNSUPPORTED;
    const lq::ggml::PlaneKind* k = nullptr;
    const int rc = gg_check(p, n_p, operand, enc, sel, n_planes, &k);
    if (rc < 0) return rc;
    const int64_t K = gg_pint(p, n_p, "K"), rows = gg_rows(planes);
    if (K <= 0 || K % k->block || rows <= 0) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof *out);
    out->tag = "ggml_q8_0";
    out->dtype = RAD_U8;
    out->rank = 2;
    out->shape[0] = rows;
    out->shape[1] = K / k->block * (int64_t)k->block_bytes;
    out->align = 64;
    out->bytes = out->shape[0] * out->shape[1];
    return RAD_OK;
}

extern "C" int r4d_ds41_ggml_pair_relayout(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* planes, int n_planes, void* dst,
                                           int64_t dst_bytes) {
    if (n_planes <= 1) return RAD_E_UNSUPPORTED;
    const lq::ggml::PlaneKind* k = nullptr;
    const int rc = gg_check(p, n_p, operand, enc, sel, n_planes, &k);
    if (rc < 0) return rc;
    const int64_t K = gg_pint(p, n_p, "K"), rows = gg_rows(planes);
    const int64_t nb = K / k->block, rb = nb * (int64_t)k->block_bytes;
    if (K <= 0 || K % k->block || rows <= 0 || dst_bytes < rows * rb) return RAD_E_SHAPE;
    const lq::ggml::PackFn pack = lq::ggml::pack_of(k->type);
    std::vector<const uint8_t*> row((size_t)n_planes);
    for (int64_t r = 0; r < rows; ++r) {
        for (int i = 0; i < n_planes; ++i) row[(size_t)i] = gg_plane_row(enc, planes, i, r);
        pack(row.data(), nb, (uint8_t*)dst + r * rb);
    }
    return RAD_OK;
}

extern "C" int r4d_ds41_ggml_pair_unrelayout(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const void* src, int64_t src_bytes,
                                             const RadTensor* planes, int n_planes) {
    if (n_planes <= 1) return RAD_E_UNSUPPORTED;
    const lq::ggml::PlaneKind* k = nullptr;
    const int rc = gg_check(p, n_p, operand, enc, sel, n_planes, &k);
    if (rc < 0) return rc;
    const int64_t K = gg_pint(p, n_p, "K"), rows = gg_rows(planes);
    const int64_t nb = K / k->block, rb = nb * (int64_t)k->block_bytes;
    if (K <= 0 || K % k->block || rows <= 0 || src_bytes < rows * rb) return RAD_E_SHAPE;
    std::vector<uint8_t*> row((size_t)n_planes);
    std::vector<void*> all((size_t)n_planes);
    for (int i = 0; i < n_planes; ++i) all[(size_t)i] = planes[i].data;
    for (int64_t r = 0; r < rows; ++r) {
        for (int i = 0; i < n_planes; ++i) row[(size_t)i] = gg_plane_row(enc, planes, i, r);
        k->unpack((const uint8_t*)src + r * rb, nb, row.data());
    }
    lq::ggml::write_shared(k->type, *enc, all.data());
    return RAD_OK;
}

extern "C" int r4d_ds41_layout_moe_mxfp4(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* planes, int n_planes, RadLayout*) {
    if (operand != 2 && operand != 3 && operand != 6 && operand != 7) return RAD_E_UNSUPPORTED;
    if (!enc || !rad_enc_is(enc, "affine")) return RAD_E_DTYPE;
    if (enc->transform[0] != '\0' || enc->n_planes != 2) return RAD_E_DTYPE;
    if (enc->plane[0].dtype != RAD_FP4E2M1 || enc->plane[0].block[1] != 1) return RAD_E_DTYPE;
    const int sc_idx = rad_enc_find(enc, "scale");
    if (sc_idx < 0 || enc->plane[sc_idx].dtype != RAD_E8M0 ||
        enc->plane[sc_idx].kind != RAD_PLANE_TILED ||
        enc->plane[sc_idx].block[0] != 1 || enc->plane[sc_idx].block[1] != 32) {
        return RAD_E_DTYPE;
    }
    const bool odd   = (operand == 6 || operand == 7);
    const bool scale = (operand == 3 || operand == 7);
    int64_t N = gg_pint(p, n_p, "N");
    int64_t K = gg_pint(p, n_p, "K");
    if (odd) {
        const int64_t n_odd = gg_pint(p, n_p, "N_odd");
        const int64_t k_odd = gg_pint(p, n_p, "K_odd");
        if (n_odd > 0) N = n_odd;
        if (k_odd > 0) K = k_odd;
    }
    const int want_plane = rad_enc_find(enc, scale ? "scale" : "codes");
    if (n_planes != 1 || !planes || !sel || want_plane < 0 || sel[0] != want_plane)
        return RAD_E_SHAPE;
    const int64_t want_cols = scale ? (K / 32) : K;
    if (planes[0].rank != 2 || planes[0].shape[0] != N || planes[0].shape[1] != want_cols ||
        (K % 128) != 0)
        return RAD_E_SHAPE;
    /* Canonical MXFP4 planes are read directly in place without relayout. */
    return RAD_E_UNSUPPORTED;
}
