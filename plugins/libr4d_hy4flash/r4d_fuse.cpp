// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* r4d_fuse.cpp -- fusion equivalence chain for ar_rmsnorm_ihc_junction.
 *
 * Pure host code (no r4d.h, no HIP), like r4d_rows.cpp and r4d_shapes.cpp, so the table compiles
 * and can be checked without ROCm.
 */

#include "r4d_plugin.h"

#include <cstring>
#include <initializer_list>

namespace {

int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (!p[i].key || std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return (int64_t)p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return (int64_t)p[i].ihi;
        return dflt;
    }
    return dflt;
}

struct Step {
    RadFuseStep* s;
    bool         ok = true;

    Step(RadFuseStep* out, const char* op) : s(out) {
        *s = RadFuseStep{};
        s->op = op;
    }

    Step& mirror(const RadParam* p, int n_p, const char* key) {
        const RadParam* f = rad_param_find(p, n_p, key);
        if (!f || s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        s->p[s->n_p++] = *f;
        return *this;
    }

    Step& pint(const char* key, long long v) {
        if (s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_INT;
        q.ival = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    Step& pf64(const char* key, double v) {
        if (s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_F64;
        q.dval = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    Step& pstr(const char* key, const char* v) {
        if (!v || s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_STR;
        q.sval = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    int wire(std::initializer_list<int> from) {
        if (!ok) return RAD_E_UNSUPPORTED;
        if (from.size() > RAD_MAX_FUSE_OPD) return RAD_E_INVAL;
        for (int v : from) s->from[s->n_from++] = (int16_t)v;
        return RAD_OK;
    }
};

}  /* namespace */

/* ar_rmsnorm_ihc_junction -- [add] -> exact all_reduce -> rmsnorm -> ihc_post
 * [-> ihc_pre -> rmsnorm [-> had_quant_act_i8g]]. */
extern "C" int r4d_fuse_ar_rmsnorm_ihc_junction(const RadParam* p, int n_p, uint64_t present,
                                                int step, RadFuseStep* out) {
    if (!out) return RAD_E_INVAL;
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows"), tail = pi(p, n_p, "tail", 1);
    if (M <= 0 || n <= 0 || hc <= 0 || (tail && rows != hc && rows != 2 * hc))
        return RAD_E_UNSUPPORTED;
    const bool add = RAD_FUSE_HAS(present, 1);
    const int y = RAD_FUSE_HAS(present, 10) ? 10 : RAD_FUSE_TMP(0);
    const int x = RAD_FUSE_HAS(present, 11) ? 11 : RAD_FUSE_TMP(1);
    int k = step;
    if (add) {
        if (k == 0) {
            Step s(out, "add");
            s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "dtype");
            return s.wire({ 0, 1, 0 });                     /* a, b, y = a */
        }
        --k;
    }
    if (k == 0) {
        Step s(out, "all_reduce");
        s.mirror(p, n_p, "world_size").pint("numel", (long long)(M * n))
         .pstr("dtype", "bf16").pint("exact", 1);
        return s.wire({ 0, RAD_FUSE_NONE });                /* x (inout), y */
    }
    --k;
    switch (k) {
    case 0: {
        Step s(out, "rmsnorm");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "eps").mirror(p, n_p, "dtype");
        return s.wire({ 0, 2, y });                         /* x = a, w_post, y */
    }
    case 1: {
        Step s(out, "ihc_post");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "hc").mirror(p, n_p, "dtype");
        return s.wire({ y, 3, 4 });                         /* y, post, h */
    }
    case 2: {
        if (!tail) return RAD_E_NOTFOUND;
        const RadParam* ie = rad_param_find(p, n_p, "ihc_eps");
        const RadParam* he = rad_param_find(p, n_p, "hc_eps");
        if (!ie || !he) return RAD_E_UNSUPPORTED;
        const bool post = rows == 2 * hc;
        Step s(out, "ihc_pre");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "hc").mirror(p, n_p, "rows")
         .pf64("eps", ie->dval).mirror(p, n_p, "hc_eps");
        if (post) s.mirror(p, n_p, "post_mag");
        s.mirror(p, n_p, "dtype");
        return s.wire({ 4, 5, 6, 7, x, post ? 3 : RAD_FUSE_NONE });   /* h, fn, scale, base, x, post */
    }
    case 3: {
        if (!tail) return RAD_E_NOTFOUND;
        Step s(out, "rmsnorm");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "eps").mirror(p, n_p, "dtype");
        return s.wire({ x, 8, 9 });                         /* x, w_next, xn */
    }
    case 4: {
        if (!tail || !RAD_FUSE_HAS(present, 12) || !RAD_FUSE_HAS(present, 13)) return RAD_E_NOTFOUND;
        Step s(out, "had_quant_act_i8g");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").pint("group", R4D_FP8_BLOCK).mirror(p, n_p, "dtype");
        return s.wire({ 9, 12, 13 });                       /* xn, xq, xs */
    }
    default:
        return RAD_E_NOTFOUND;
    }
}
