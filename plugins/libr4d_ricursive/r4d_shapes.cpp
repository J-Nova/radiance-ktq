// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Deadcode, keptn42, and the radiance contributors
// Derived from StillDeadcode/radiance kernels/libr4d and arch/common (v2.9.0), modified for KTQ.
/* r4d_shapes.cpp -- operand shape and content descriptions for libr4d_ricursive.
 *
 * Pure host C++ (no r4d.h, no <hip/hip_runtime.h>), matching the launch shims in the HIP units.
 */

#include <climits>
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

RadOpdDesc opd_idx(int64_t d0, int64_t d1, int64_t idx_max, int64_t konst = -1) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, d0, d1);
    d.fill      = RAD_FILL_INDEX;
    d.idx_max   = idx_max;
    d.idx_const = konst;
    return d;
}

RadOpdDesc opd_none() {
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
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

/* attn_paged: [q_len, n_head, head_dim], KV cache [nblk, kvh, bs, 2*hd (+ 4 for i8)],
 * block_table, seqused, absent descales/cu_seqlens, out. */
extern "C" int r4d_shape_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t q_len = pi(p, n_p, "q_len");
    const int64_t hd    = pi(p, n_p, "head_dim");
    const int64_t gqa   = pi(p, n_p, "gqa");
    const int64_t bs    = pi(p, n_p, "block_size");
    const int64_t nh    = pi(p, n_p, "n_head");
    if (q_len <= 0 || hd <= 0 || gqa <= 0 || bs <= 0 || nh <= 0 || nh % gqa)
        return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    int64_t ctx = pi(p, n_p, "ctx", 0);
    if (ctx < q_len) ctx = q_len;
    const int64_t nblk = (ctx + bs - 1) / bs;
    const uint32_t Q  = dt_act(p, n_p, "q_dtype");
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    const int64_t kvrow = (KV == (uint32_t)RAD_I8) ? (2 * hd + 4) : (2 * hd);
    const RadOpdDesc l[] = {
        opd(Q, q_len, nh, hd),
        opd(KV, nblk, kvh, bs, kvrow),
        opd_idx(1, nblk, nblk),
        opd_idx(1, 0, 0, ctx),
        opd_none(),
        opd_none(),
        opd_none(),
        opd(Q, q_len, nh, hd),
    };
    R4D_PICK(l);
}

/* dflash_conv: x [T, H], delta [T, 2, taps, NG], base [taps, H], out [T, H]. */
extern "C" int r4d_shape_dflash_conv(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t NG   = pi(p, n_p, "NG");
    const int64_t grp  = pi(p, n_p, "group_size");
    const uint32_t D   = dt_act(p, n_p, "dtype");
    if (T <= 0 || H <= 0 || grp <= 0 || NG <= 0 || taps <= 0) return RAD_E_UNSUPPORTED;
    if (H % (grp * 8) || NG != H / grp) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, T, H),
        opd(D, T, 2, taps, NG),
        opd(D, taps, H),
        opd(D, T, H),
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
    const int64_t cgrp = pi(p, n_p, "group_size");
    const int64_t NG   = pi(p, n_p, "NG");
    const int64_t grp  = pi(p, n_p, "group", 128);
    if (T <= 0 || H <= 0 || taps != 4 || cgrp != 16 || NG <= 0 ||
        (grp != 128 && grp != 256) || (H % grp) != 0 || NG != H / cgrp)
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
    const int64_t cgrp = pi(p, n_p, "group_size");
    const int64_t NG   = pi(p, n_p, "NG");
    if (T <= 0 || H <= 0 || taps != 4 || cgrp != 16 || NG <= 0 ||
        (H % 32) != 0 || NG != H / cgrp)
        return RAD_E_UNSUPPORTED;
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

/* dflash_conv_quant_fp8: x [T, H], delta [T, taps*NG], base [taps, H], q [T, H] f8e4m3,
 * scale [T, H/group] f32. */
extern "C" int r4d_shape_dflash_conv_quant_fp8(const RadParam* p, int n_p, int operand,
                                               RadOpdDesc* out) {
    const int64_t T    = pi(p, n_p, "T");
    const int64_t H    = pi(p, n_p, "hidden_size");
    const int64_t taps = pi(p, n_p, "taps");
    const int64_t cgrp = pi(p, n_p, "group_size");
    const int64_t NG   = pi(p, n_p, "NG");
    const int64_t grp  = pi(p, n_p, "group", 128);
    if (T <= 0 || H <= 0 || taps != 4 || cgrp != 16 || NG <= 0 ||
        grp != 128 || (H % 128) != 0 || NG != H / cgrp)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, T, H),
        opd(D, T, taps * NG),
        opd(D, taps, H),
        opd((uint32_t)RAD_F8E4M3, T, H),
        opd((uint32_t)RAD_F32, T, H / grp),
    };
    R4D_PICK(l);
}

/* valres_lerp: valres [M, hidden], normed [M, hidden], lambda [1], out [M, hidden]. */
extern "C" int r4d_shape_valres_lerp(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M      = pi(p, n_p, "M");
    const int64_t hidden = pi(p, n_p, "hidden");
    const uint32_t D     = dt_act(p, n_p, "dtype");
    if (M <= 0 || hidden <= 0 || D != (uint32_t)RAD_BF16) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, hidden),
        opd(D, M, hidden),
        opd((uint32_t)RAD_F32, 1),
        opd(D, M, hidden),
    };
    R4D_PICK(l);
}

/* swiglu_clamped: gate_up [M, 2*n], y [M, n]. */
extern "C" int r4d_shape_swiglu_clamped(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    if (M <= 0 || n <= 0 || n > INT_MAX / 2 || D != (uint32_t)RAD_BF16) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, 2 * n),
        opd(D, M, n),
    };
    R4D_PICK(l);
}
