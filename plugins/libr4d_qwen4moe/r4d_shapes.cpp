// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42
/* r4d_shapes.cpp -- operand shape and content descriptions for libr4d_qwen4moe.
 *
 * Pure host C++ (no r4d.h, no <hip/hip_runtime.h>).
 */

#include <cstdlib>
#include <cstring>
#include "r4d_plugin.h"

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

RadOpdDesc opd_absent() {
    RadOpdDesc d{};
    d.flags = RAD_OPD_F_ABSENT;
    return d;
}

int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n) {
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i) {
        if (list[i].flags & RAD_OPD_F_ABSENT) continue;
        if (list[i].rank == 0 || list[i].rank > RAD_MAX_RANK) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < list[i].rank; ++d)
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
    }
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

#define R4D_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    return (int64_t)rad_param_getdim(p, n_p, k, (long long)dflt);
}

uint32_t dt_act(const RadParam* p, int n_p, const char* key) {
    const uint32_t dt = rad_dtype_parse(r4d_pgets(p, n_p, key));
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

}  /* namespace */

/* qsa_score: [M, heads*n], [blocks, n], [seqs, blocks], [seqs+1, 1], [seqs, 1], [M, blocks]. */
extern "C" int r4d_shape_qsa_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t h  = pi(p, n_p, "heads");
    const int64_t nb = pi(p, n_p, "blocks");
    const int64_t s  = pi(p, n_p, "seqs", 1);
    if (n <= 0 || h <= 0 || nb <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, h * n),
        opd(D, nb, n),
        opd_idx(s, nb, 0),
        opd_idx(s + 1, 1, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd_idx(s, 1, nb + 1),
        opd((uint32_t)RAD_F32, M, nb),
    };
    R4D_PICK(l);
}

/* dflash_conv_had_quant_i8g: x [T, H], delta [T, taps*NG], base [taps, H], q [T, H] i8,
 * scale [T, H/group] f32. */
extern "C" int r4d_shape_dflash_conv_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                   RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    const int64_t grp  = pi(p, n_p, "group", 128);
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0 || grp <= 0 || (H % grp) != 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd((uint32_t)RAD_I8, T, H),
        opd((uint32_t)RAD_F32, T, H / grp),
    };
    R4D_PICK(l);
}

/* dflash_conv_add_rmsnorm: src [T, H], delta [T, taps*NG], base [taps, H], x [T, H],
 * w [H] f32, y [T, H]. */
extern "C" int r4d_shape_dflash_conv_add_rmsnorm(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd(D, T, H),
        opd((uint32_t)RAD_F32, H),
        opd(D, T, H),
    };
    R4D_PICK(l);
}

/* qsa_work_bkey_tail: k [M, n], pos [M], cu [seqs+1], state [seqs, 1, ring, n], sidx [seqs, 1],
 * bt [seqs, blocks], w [n] f32, rope [3, M] (optional), page [work], bpos [work] or [work, 3],
 * nc [seqs], cache [pages, n] (optional). */
extern "C" int r4d_shape_qsa_work_bkey_tail(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M     = pi(p, n_p, "M");
    const int64_t n     = pi(p, n_p, "n");
    const int64_t ratio = pi(p, n_p, "ratio", 4);
    const int64_t ring  = pi(p, n_p, "ring");
    const int64_t seqs  = pi(p, n_p, "seqs", 1);
    int64_t       work  = pi(p, n_p, "work", 0);
    if (M <= 0 || n <= 0 || ratio <= 0 || ring < ratio || seqs <= 0) return RAD_E_UNSUPPORTED;
    if (work <= 0) work = (M + ratio - 1) / ratio + seqs;
    const int64_t blocks = work > 0 ? work : 1;
    const char* mode = r4d_pgets(p, n_p, "mode");
    const bool mc = mode && (std::strcmp(mode, "mrope") == 0 || std::strcmp(mode, "imrope") == 0);
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd_idx(M, 0, M),
        opd_idx(seqs + 1, 0, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd(D, seqs, 1, ring, n),
        opd_idx(seqs, 1, seqs),
        opd_idx(seqs, blocks, blocks),
        opd((uint32_t)RAD_F32, n),
        mc ? opd_idx(3, M, M) : opd_absent(),
        opd_idx(work, 0, blocks),
        mc ? opd_idx(work, 3, M) : opd_idx(work, 0, M),
        opd_idx(seqs, 0, blocks + 1),
        opd(D, blocks, n),
    };
    R4D_PICK(l);
}
