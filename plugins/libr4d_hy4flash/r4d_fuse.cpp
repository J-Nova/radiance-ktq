// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Code000, Deadcode, keptn42, and the radiance contributors
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* r4d_fuse.cpp -- the chain of unfused ops each fused kernel computes in one launch.
 *
 * `RadKernelInfo::replaces` (rad_abi.h) makes a fused row's claim to be byte-identical to the ops
 * it replaces executable. Most of libr4d's fusions have no libref kernel, so this is their only
 * oracle: a caller runs the fused row against its chain built from this plugin's own unfused rows,
 * and expects identical bytes, not a tolerance.
 *
 * The authority for each chain is the device kernel, not the row's prose, and each chain names the
 * source that decides it. Exactness often comes down to one `f2bf`: the fp8 folds round their
 * intermediate to bf16 and read it back so the fused and unfused forms agree; the int8 folds do
 * not, because their reference is a different pair. A kernel that is merely close to a sequence
 * publishes no hook (rad_abi.h): a false failure is worse than a skip.
 *
 * Pure host code (no r4d.h, no HIP), like r4d_rows.cpp and r4d_shapes.cpp, so the tables compile
 * and can be read without ROCm.
 */

#include "r4d_plugin.h"

#include <cstring>
#include <initializer_list>

namespace {

/* ==================================================================== reading the fused geometry
 *
 * Not r4d_pgeti_or(): that reads RAD_P_INT only, which suits a launch (every range has collapsed
 * to the band's value), but this hook, like `opd_shape`, can see ranges still open. A RAD_P_RANGE
 * reads as its high bound, as in the operand descriptions the caller's buffers were sized from. */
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

/* Fused operand i when `present` has it, else RAD_FUSE_NONE: the wiring of an optional operand. */
int16_t opt_opd(uint64_t present, int i) {
    return RAD_FUSE_HAS(present, i) ? (int16_t)i : (int16_t)RAD_FUSE_NONE;
}

/* ==================================================================== building one step
 *
 * A step names its op, then its parameters in the step op's spelling, then its operand wiring in
 * the step op's schema order, so the operand count can be checked by eye against r4d_rows.cpp
 * (the ABI checks it too).
 *
 * `ok` records a required parameter the fused geometry lacks, and wire() refuses the step. A step
 * resolved at the wrong geometry would produce a difference that reads as a kernel fault.
 */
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

    Step& mirror_opt(const RadParam* p, int n_p, const char* key) {
        const RadParam* f = rad_param_find(p, n_p, key);
        if (!f) return *this;
        return mirror(p, n_p, key);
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

/* ==========================================================================================
 * mla_expand_gate -- mla_project_kv(mode=expand), then gate_mul over its output.
 *
 * Operands: [0] x  [1] w  [2] g  [3] y
 */
extern "C" int r4d_fuse_mla_expand_gate(const RadParam* p, int n_p, uint64_t present, int step,
                                        RadFuseStep* out) {
    (void)present;
    if (!out) return RAD_E_INVAL;
    const int64_t heads = pi(p, n_p, "heads"), vd = pi(p, n_p, "v_dim");
    if (heads <= 0 || vd <= 0) return RAD_E_UNSUPPORTED;
    switch (step) {
    case 0: {
        Step s(out, "mla_project_kv");
        s.mirror(p, n_p, "M").mirror(p, n_p, "heads").mirror(p, n_p, "k_dim")
         .mirror(p, n_p, "v_dim").mirror(p, n_p, "latent_dim").pstr("mode", "expand")
         .mirror(p, n_p, "dtype");
        /* x, w, y = the temporary */
        return s.wire({ 0, 1, RAD_FUSE_TMP(0) });
    }
    case 1: {
        Step s(out, "gate_mul");
        s.mirror(p, n_p, "M").pint("n", heads * vd).mirror(p, n_p, "dtype");
        /* a = the expansion, g, y */
        return s.wire({ RAD_FUSE_TMP(0), 2, 3 });
    }
    default:
        return RAD_E_NOTFOUND;
    }
}

/* ==========================================================================================
 * qsa_work_pool_tail -- qsa_work, idx_pool_gated over its stage, then qsa_tail_store (K-24).
 * (row: qsa_work_pool_tail_bf16; kernel: libr4d_hy4flash/r4d_qsa_work_pool_tail_bf16.hip)
 *
 * Operands: [0] k  [1] pos  [2] cu  [3] state  [4] sidx  [5] bt  [6] wv  [7] wg  [8] ape
 *           [9] gain  [10] rope?  [11] page  [12] bpos  [13] nc  [14] cache?
 */
extern "C" int r4d_fuse_qsa_work_pool_tail(const RadParam* p, int n_p, uint64_t present, int step,
                                           RadFuseStep* out) {
    if (!out) return RAD_E_INVAL;
    const int64_t M = pi(p, n_p, "M"), r = pi(p, n_p, "ratio", 4),
                  g = pi(p, n_p, "ring", r);
    const int64_t W = pi(p, n_p, "work", 1);
    if (M <= 0 || r <= 0 || g < r || W <= 0) return RAD_E_UNSUPPORTED;
    if (!RAD_FUSE_HAS(present, 14)) return RAD_E_UNSUPPORTED;   /* no cache, no pool output */
    if (M > g - r + 1) return RAD_E_UNSUPPORTED;               /* see above: the kernel left it */
    switch (step) {
    case 0: {
        Step s(out, "qsa_work");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "ratio")
         .mirror(p, n_p, "ring").mirror(p, n_p, "seqs");
        if (rad_param_find(p, n_p, "work")) s.mirror(p, n_p, "work");
        else s.pint("work", W);
        s.mirror(p, n_p, "dtype");
        /* k, pos, cu, state, sidx, bt, rope, stage = the temporary, page, bpos, nc */
        return s.wire({ 0, 1, 2, 3, 4, 5, opt_opd(present, 10), RAD_FUSE_TMP(0), 11, 12, 13 });
    }
    case 1: {
        Step s(out, "idx_pool_gated");
        /* One row a block, which is the page width, not the step's token count. */
        s.pint("M", W).mirror(p, n_p, "n").mirror(p, n_p, "ratio")
         .mirror(p, n_p, "rotary_dim").mirror(p, n_p, "eps").mirror(p, n_p, "theta")
         .mirror(p, n_p, "mode").mirror_opt(p, n_p, "sections")
         .mirror_opt(p, n_p, "block_size").mirror(p, n_p, "dtype");
        /* k = the stage, wv, wg, ape, gain, pos = bpos, page, cache, out = none */
        return s.wire({ RAD_FUSE_TMP(0), 6, 7, 8, 9, 12, 11, 14, RAD_FUSE_NONE });
    }
    case 2: {
        Step s(out, "qsa_tail_store");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "ratio")
         .mirror(p, n_p, "ring").mirror(p, n_p, "seqs").mirror(p, n_p, "dtype");
        return s.wire({ 0, 1, 2, 3, 4 });              /* k, pos, cu, state, sidx */
    }
    default:
        return RAD_E_NOTFOUND;
    }
}

/* ==========================================================================================
 * mla_expand_gate_had_quant_i8g -- the expansion, gate_mul over it, then had_quant_act_i8g (G-3c).
 *
 * Operands: [0] x  [1] w  [2] g  [3] q  [4] scale  [5] out_bf16?
 */
extern "C" int r4d_fuse_mla_expand_gate_had_quant_i8g(const RadParam* p, int n_p, uint64_t present,
                                                      int step, RadFuseStep* out) {
    if (!out) return RAD_E_INVAL;
    const int64_t heads = pi(p, n_p, "heads"), vd = pi(p, n_p, "v_dim");
    if (heads <= 0 || vd <= 0 || pi(p, n_p, "group", R4D_FP8_BLOCK) != R4D_FP8_BLOCK)
        return RAD_E_UNSUPPORTED;
    const int16_t mid = RAD_FUSE_HAS(present, 5) ? (int16_t)5 : RAD_FUSE_TMP(1);
    switch (step) {
    case 0: {
        Step s(out, "mla_project_kv");
        s.mirror(p, n_p, "M").mirror(p, n_p, "heads").mirror(p, n_p, "k_dim")
         .mirror(p, n_p, "v_dim").mirror(p, n_p, "latent_dim").pstr("mode", "expand")
         .mirror(p, n_p, "dtype");
        return s.wire({ 0, 1, RAD_FUSE_TMP(0) });   /* x, w, y */
    }
    case 1: {
        Step s(out, "gate_mul");
        s.mirror(p, n_p, "M").pint("n", heads * vd).mirror(p, n_p, "dtype");
        return s.wire({ RAD_FUSE_TMP(0), 2, mid }); /* a, g, y */
    }
    case 2: {
        Step s(out, "had_quant_act_i8g");
        s.mirror(p, n_p, "M").pint("n", heads * vd).mirror(p, n_p, "group").mirror(p, n_p, "dtype");
        return s.wire({ mid, 3, 4 });               /* x, q, scale */
    }
    default:
        return RAD_E_NOTFOUND;
    }
}

/* ==========================================================================================
 * add_rmsnorm -- add (x += a), then rmsnorm of the x it wrote.
 * (row: add_rmsnorm_bf16; kernel: libr4d_hy4flash/r4d_model_bf16.hip, add_rmsnorm_kernel)
 *
 * Operands: [0] x  [1] a  [2] w  [3] y
 */
extern "C" int r4d_fuse_add_rmsnorm(const RadParam* p, int n_p, uint64_t present, int step,
                                    RadFuseStep* out) {
    (void)present;
    if (!out) return RAD_E_INVAL;
    switch (step) {
    case 0: {
        Step s(out, "add");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "dtype");
        /* a = x, b = the addend, y = x */
        return s.wire({ 0, 1, 0 });
    }
    case 1: {
        Step s(out, "rmsnorm");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "eps").mirror(p, n_p, "dtype")
         .mirror_opt(p, n_p, "wadd").mirror_opt(p, n_p, "mult");
        return s.wire({ 0, 2, 3 });
    }
    default:
        return RAD_E_NOTFOUND;
    }
}

/* ==========================================================================================
 * rmsnorm_ihc_junction -- [add] -> rmsnorm -> ihc_post [-> ihc_pre -> rmsnorm [-> had_quant_act_i8g]]
 */
namespace {
int fuse_ihc_junction(const RadParam* p, int n_p, uint64_t present, int step, RadFuseStep* out,
                      bool ar) {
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
    if (ar) {
        if (k == 0) {
            Step s(out, "all_reduce");
            s.mirror(p, n_p, "world_size").pint("numel", (long long)(M * n))
             .pstr("dtype", "bf16").pint("exact", 1);
            return s.wire({ 0, RAD_FUSE_NONE });            /* x (inout), y */
        }
        --k;
    }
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
        /* G-3b: the codes of the next block's input norm, had_quant_act_i8g over xn */
        if (!tail || !RAD_FUSE_HAS(present, 12) || !RAD_FUSE_HAS(present, 13)) return RAD_E_NOTFOUND;
        Step s(out, "had_quant_act_i8g");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").pint("group", R4D_FP8_BLOCK).mirror(p, n_p, "dtype");
        return s.wire({ 9, 12, 13 });                       /* xn, xq, xs */
    }
    default:
        return RAD_E_NOTFOUND;
    }
}
}  /* namespace */

extern "C" int r4d_fuse_rmsnorm_ihc_junction(const RadParam* p, int n_p, uint64_t present,
                                             int step, RadFuseStep* out) {
    return fuse_ihc_junction(p, n_p, present, step, out, false);
}

/* ar_rmsnorm_ihc_junction -- [add] -> exact all_reduce -> rmsnorm_ihc_junction's chain. */
extern "C" int r4d_fuse_ar_rmsnorm_ihc_junction(const RadParam* p, int n_p, uint64_t present,
                                                int step, RadFuseStep* out) {
    return fuse_ihc_junction(p, n_p, present, step, out, true);
}

/* ==========================================================================================
 * engram_gate_ihc_attn -- engram_gate -> ihc_pre -> rmsnorm [-> had_quant_act_i8g].
 * (kernel: libr4d_hy4flash/r4d_engram_bf16.hip)
 *
 * Operands: [0] key  [1] val  [2] mask  [3] w_key  [4] w_query  [5] w_val  [6] w_branch
 *           [7] h (inout)  [8] fn  [9] scale  [10] base  [11] w_next  [12] xn
 *           [13] post?  [14] x?  [15] xq?  [16] xs?
 */
extern "C" int r4d_fuse_engram_gate_ihc_attn(const RadParam* p, int n_p, uint64_t present, int step,
                                             RadFuseStep* out) {
    if (!out) return RAD_E_INVAL;
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows");
    if (M <= 0 || n <= 0 || hc <= 0 || (rows != hc && rows != 2 * hc)) return RAD_E_UNSUPPORTED;
    const bool post = rows == 2 * hc;
    if (post && !RAD_FUSE_HAS(present, 13)) return RAD_E_UNSUPPORTED;
    if (!post && RAD_FUSE_HAS(present, 13)) return RAD_E_UNSUPPORTED;
    if (RAD_FUSE_HAS(present, 15) != RAD_FUSE_HAS(present, 16)) return RAD_E_UNSUPPORTED;
    const RadParam* eg_eps = rad_param_find(p, n_p, "engram_eps");
    const RadParam* eps = rad_param_find(p, n_p, "eps");
    const RadParam* ie = rad_param_find(p, n_p, "ihc_eps");
    const RadParam* he = rad_param_find(p, n_p, "hc_eps");
    if (!eg_eps || !eps || !he) return RAD_E_UNSUPPORTED;
    if (post && !rad_param_find(p, n_p, "post_mag")) return RAD_E_UNSUPPORTED;
    const bool codes = RAD_FUSE_HAS(present, 15) && RAD_FUSE_HAS(present, 16);
    if (codes && ((n % R4D_FP8_BLOCK) != 0 || pi(p, n_p, "group", R4D_FP8_BLOCK) != R4D_FP8_BLOCK))
        return RAD_E_UNSUPPORTED;
    const int x = RAD_FUSE_HAS(present, 14) ? 14 : RAD_FUSE_TMP(0);
    switch (step) {
    case 0: {
        Step s(out, "engram_gate");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "hc")
         .pf64("eps", eg_eps->dval).mirror(p, n_p, "dtype");
        return s.wire({ 0, 1, 2, 3, 4, 5, 6, 7 });
    }
    case 1: {
        Step s(out, "ihc_pre");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "hc").mirror(p, n_p, "rows")
         .pf64("eps", ie ? ie->dval : eps->dval).mirror(p, n_p, "hc_eps");
        if (post) s.mirror(p, n_p, "post_mag");
        s.mirror(p, n_p, "dtype");
        return s.wire({ 7, 8, 9, 10, x, post ? 13 : RAD_FUSE_NONE });
    }
    case 2: {
        Step s(out, "rmsnorm");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "eps").mirror(p, n_p, "dtype");
        return s.wire({ x, 11, 12 });
    }
    case 3: {
        if (!codes) return RAD_E_NOTFOUND;
        Step s(out, "had_quant_act_i8g");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").pint("group", R4D_FP8_BLOCK)
         .mirror(p, n_p, "dtype");
        return s.wire({ 12, 15, 16 });
    }
    default:
        return RAD_E_NOTFOUND;
    }
}
