// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* r4d_shapes.cpp -- operand shape and content descriptions for libr4d_bailing.
 *
 * Pure host C++ (no <hip/hip_runtime.h>), matching stock libr4d/r4d_shapes.cpp.
 */

#include "r4d_plugin.h"

#include <cstdint>

namespace {

RadOpdDesc opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0, int64_t d3 = 0) {
    RadOpdDesc d{};
    d.dtype     = dt;
    d.fill      = RAD_FILL_NORMAL;
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

RadOpdDesc opd_idx(int64_t d0, int64_t d1, int64_t idx_max, int64_t konst = -1,
                   uint32_t flags = 0) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, d0, d1);
    d.fill      = RAD_FILL_INDEX;
    d.idx_max   = idx_max;
    d.idx_const = konst;
    d.flags     = flags;
    return d;
}

int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n) {
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i) {
        if (list[i].flags & RAD_OPD_F_ABSENT) continue;
        if (list[i].rank == 0 || list[i].rank > RAD_MAX_RANK) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < list[i].rank; ++d) {
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
        }
    }
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

#define R4D_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    return (int64_t)rad_param_getdim(p, n_p, k, (long long)dflt);
}

} /* namespace */

/* mla_expand_paged: exact match to stock libr4d/r4d_shapes.cpp. */
extern "C" int r4d_shape_mla_expand_paged(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M");
    const int64_t h   = pi(p, n_p, "heads");
    const int64_t L   = pi(p, n_p, "latent_dim");
    const int64_t R   = pi(p, n_p, "rope_dim");
    const int64_t bs  = pi(p, n_p, "block_size");
    const int64_t off = pi(p, n_p, "offset", 0);
    const int64_t ns  = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0 || off < 0 || ns <= 0) {
        return RAD_E_UNSUPPORTED;
    }
    const int64_t blocks = (off + M + bs - 1) / bs;
    const int64_t pages  = ns * ((M + bs - 1) / bs);
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, blocks, 1, bs, L + R),
        opd_idx(ns, blocks, blocks),
        opd_idx(ns, 0, 0, off + M),
        opd((uint32_t)RAD_BF16, h * 256, L),
        opd((uint32_t)RAD_BF16, pages, h, bs, 512),
        opd_idx(2, 0, off + M),
        opd_idx(ns, 0, 0, M),
    };
    R4D_PICK(list);
}

/* mla_expand_rows: exact match to stock libr4d/r4d_shapes.cpp. */
extern "C" int r4d_shape_mla_expand_rows(const RadParam* p, int n_p, int operand,
                                         RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t h  = pi(p, n_p, "heads");
    const int64_t L  = pi(p, n_p, "latent_dim");
    const int64_t R  = pi(p, n_p, "rope_dim");
    const int64_t bs = pi(p, n_p, "block_size", 16);
    const int64_t ns = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0 || ns <= 0) {
        return RAD_E_UNSUPPORTED;
    }
    const int64_t pages = ns * ((M + bs - 1) / bs);
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, L + R),
        opd((uint32_t)RAD_BF16, h * 256, L),
        opd_idx(ns + 1, 0, M, -1, RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_BF16, pages, h, bs, 512),
        opd_idx(ns, pages, pages),
    };
    R4D_PICK(list);
}
