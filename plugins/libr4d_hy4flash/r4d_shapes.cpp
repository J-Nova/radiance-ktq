// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* r4d_shapes.cpp -- the extent and content domain of each operand of an op at a geometry.
 * Pure host code (no r4d.h, no HIP), like r4d_rows.cpp, so the tables compile without ROCm.
 */

#include "r4d_plugin.h"
#include "r4d_row_i8_geom.h"

namespace {

RadOpdDesc opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0, int64_t d3 = 0) {
    RadOpdDesc d{};
    d.dtype     = dt;
    d.fill      = RAD_FILL_NORMAL;
    /* -1 is "draw"; set explicitly though the caller pre-initialises it. */
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

/* An index operand. `idx_max` is the exclusive upper bound of the draw; 0 means the previous
 * operand's leading extent (the ABI default, right for a gather from the operand before it).
 * `konst >= 0` fills every element with that value. Always i32: every index libr4d reads is signed
 * 32-bit, and the sampler's u32 spellings (`dt_i32` accepts either) are the same bytes. */
RadOpdDesc opd_idx(int64_t d0, int64_t d1, int64_t idx_max, int64_t konst = -1,
                   uint32_t flags = 0) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, d0, d1);
    d.fill      = RAD_FILL_INDEX;
    d.idx_max   = idx_max;
    d.idx_const = konst;
    d.flags     = flags;
    return d;
}

/* An optional operand this description does not pass. One entry per schema operand is still
 * emitted, so absence needs a spelling; to the ABI it means a null RadTensor. */
RadOpdDesc opd_none() {
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
    return d;
}


/* Hands out operand `operand` of a list after checking the whole list, so a geometry missing a
 * parameter declines every operand rather than describing a few and declining the rest. A
 * non-positive extent means a needed parameter was absent or zero: RAD_E_UNSUPPORTED, not
 * RAD_E_SHAPE, which would read as a tool bug. An index outside the list is a bug here or in the
 * schema, reported as RAD_E_SHAPE. */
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

/* ==================================================================== parameters
 *
 * `M` and other ranged parameters read as the band's bound, not any one step's row count (as in
 * every shim here; see the dflash_select shim in r4d_dflash_select_bf16.hip). Buffers must hold the whole band
 * the kernel was selected for.
 */
/* Not r4d_pgeti_or(): that reads RAD_P_INT only, which suits a launch (every range has collapsed),
 * but this hook can see ranges still open. rad_param_getdim (ABI, shared by both plugins) reads a
 * RAD_P_RANGE as its high bound. Unlike ref's reader it rejects a string spelling of an integer,
 * because this plugin's shims read RAD_P_INT only and describing a geometry the launch refuses
 * would turn a skip into a failure. */
int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    return (int64_t)rad_param_getdim(p, n_p, k, (long long)dflt);
}

/* The ABI's parser (static inline in rad_types.h), so the accepted spellings match libref's; a
 * local subset would refuse what libref accepts and show up as a libr4d gap. It also carries the
 * `all_reduce` synonyms (arch blocks declare `bf16`/`fp32`, core/sample/sampler.cpp `f32`). */
uint32_t dt_of(const char* s) { return rad_dtype_parse(s); }

uint32_t dt_par(const RadParam* p, int n_p, const char* key) {
    return dt_of(r4d_pgets(p, n_p, key));
}

/* The activation element type. An unknown `dtype` is usually a quantisation scheme ("fp8a8",
 * "w4a8") rather than an element width, and activations are bf16 unless stated, so that is the
 * fallback; an invalid dtype would size a zero-byte buffer. `cast` uses dt_par instead, because
 * there an unknown dtype is a pair the row cannot serve. */
uint32_t dt_act(const RadParam* p, int n_p, const char* key) {
    const uint32_t dt = dt_par(p, n_p, key);
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

}  /* namespace */
extern "C" int r4d_shape_embed_lookup(const RadParam* p, int n_p, int operand,
                                      RadOpdDesc* out) {

    const int64_t M  = pi(p, n_p, "M");
    const int64_t ne = pi(p, n_p, "n_embd");
    const int64_t nv = pi(p, n_p, "n_vocab");
    const int64_t vo = pi(p, n_p, "vocab_offset", 0);
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        /* A token id indexes the table, which is the next operand, so the ABI default (the
         * previous operand's extent) is wrong and the bound is stated. Under a vocab shard ids
         * are global, so the bound is vo + nv; drawing only within the slice would never exercise
         * the zero-row path the following all_reduce depends on. */
        opd_idx(M, 0, vo + nv),
        opd(D, nv, ne),
        opd(D, M, ne),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_embed_lookup_q(const RadParam* p, int n_p, int operand,
                                        RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t ne = pi(p, n_p, "n_embd");
    const int64_t nv = pi(p, n_p, "n_vocab");
    const int64_t vo = pi(p, n_p, "vocab_offset", 0);
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd_idx(M, 0, vo + nv),
        opd((uint32_t)RAD_F8E4M3, nv, ne),
        opd(D, 1),
        opd(D, M, ne),
        opd_none(),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_gather_rows(const RadParam* p, int n_p, int operand,
                                     RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        /* Four times the output rows, so the gather is not the identity (with an M-row source,
         * idx[i] == i is plausible and passes a broken kernel). */
        opd(D, 4 * M, n),
        opd_idx(M, 0, 4 * M),
        opd(D, M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_gather_rows_u8(const RadParam* p, int n_p, int operand,
                                        RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_U8, 4 * M, n),
        opd_idx(M, 0, 4 * M),
        opd((uint32_t)RAD_U8, M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_scatter_rows_u8(const RadParam* p, int n_p, int operand,
                                         RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_U8, M, n),
        opd_idx(M, 0, 4 * M, -1, RAD_OPD_F_IDX_UNIQUE),
        opd((uint32_t)RAD_U8, 4 * M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_scatter_rows_bf16(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd_idx(M, 0, 4 * M, -1, RAD_OPD_F_IDX_UNIQUE),
        opd((uint32_t)RAD_BF16, 4 * M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_cast(const RadParam* p, int n_p, int operand,
                              RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    /* The rows serve bf16 -> bf16 and f32 -> f32 (strided row copies), bf16 -> f32, bf16 -> f16
     * and f32 -> bf16, and the shims refuse any other pair, so another pair is declined here. */
    const uint32_t f = dt_par(p, n_p, "from"), t = dt_par(p, n_p, "to");
    const uint32_t bf = (uint32_t)RAD_BF16, f32 = (uint32_t)RAD_F32, f16 = (uint32_t)RAD_F16;
    const uint32_t i32 = (uint32_t)RAD_I32;
    if (!(f == bf && (t == bf || t == f32 || t == f16)) && !(f == f32 && (t == bf || t == f32)) &&
        !(f == i32 && t == i32))
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = { opd(f, M, n), opd(t, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_rmsnorm(const RadParam* p, int n_p, int operand,
                                 RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd((uint32_t)RAD_F32, n),      /* the gain; see the family note above */
        opd(D, M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_add_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd(D, M, n),
        opd((uint32_t)RAD_F32, n),
        opd(D, M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_layernorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, n), opd(D, n), opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_grid_embed(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), side = pi(p, n_p, "side");
    const uint32_t D = dt_act(p, n_p, "dtype");
    /* Coordinates drawn over the table's side, so some rows fall past their grid's last row and
     * exercise the clamped taps as well as the interior ones. */
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, side * side, n), opd_idx(4, M, side) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_grid_embed_cpe(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), side = pi(p, n_p, "side");
    const int64_t npre = rad_param_geti(p, n_p, "n_prefix", 1);
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, side * side, n), opd_idx(4, M, side),
                             opd(D, npre > 0 ? npre : 1, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_gemm_nt_bias(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), K = pi(p, n_p, "K");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, K), opd(D, N, K), opd(D, N), opd(D, M, N), opd(D, M, N) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_ihc_pre(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows");
    if (hc < 1 || (rows != hc && rows != 2 * hc)) return RAD_E_UNSUPPORTED;
    const bool post = rows == 2 * hc;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hc * n), opd((uint32_t)RAD_F32, rows, hc * n),
        opd((uint32_t)RAD_F32, post ? 2 : 1), opd((uint32_t)RAD_F32, rows), opd(D, M, n),
        post ? opd((uint32_t)RAD_F32, M, hc) : opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_ihc_post(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_F32, M, hc), opd(D, M, hc * n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_rmsnorm_ihc_junction(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows"), tail = pi(p, n_p, "tail", 1);
    if (hc < 1 || (tail && rows != hc && rows != 2 * hc)) return RAD_E_UNSUPPORTED;
    const bool post = rows == 2 * hc;
    const bool codes = pi(p, n_p, "group", 0) == R4D_FP8_BLOCK;   /* G-3b: xq, xs described */
    const uint32_t D = dt_act(p, n_p, "dtype"), F = (uint32_t)RAD_F32;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(F, n), opd(F, M, hc), opd(D, M, hc * n),
        tail ? opd(F, rows, hc * n) : opd_none(), tail ? opd(F, post ? 2 : 1) : opd_none(),
        tail ? opd(F, rows) : opd_none(), tail ? opd(F, n) : opd_none(),
        tail ? opd(D, M, n) : opd_none(), opd(D, M, n), tail ? opd(D, M, n) : opd_none(),
        tail && codes ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        tail && codes ? opd((uint32_t)RAD_F32, M, n / R4D_FP8_BLOCK) : opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_gate_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mla_project_kv(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim");
    const char* mode = rad_param_gets(p, n_p, "mode", "");
    const bool absorb = !std::strcmp(mode, "absorb");
    if (!absorb && std::strcmp(mode, "expand")) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc d[] = { opd(D, M, h, absorb ? kd : l), opd(D, h * (kd + vd), l),
        opd(D, M, h, absorb ? l : vd) };
    R4D_PICK(d);
}

extern "C" int r4d_shape_mla_expand_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc d[] = { opd(D, M, h, l), opd(D, h * (kd + vd), l), opd(D, M, h * vd),
        opd(D, M, h, vd) };
    R4D_PICK(d);
}

extern "C" int r4d_shape_mla_expand_gate_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                       RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim"),
                  g = pi(p, n_p, "group", R4D_FP8_BLOCK);
    const uint32_t D = dt_act(p, n_p, "dtype");
    if (g != R4D_FP8_BLOCK || (h * vd) % g) return RAD_E_UNSUPPORTED;
    const RadOpdDesc d[] = { opd(D, M, h, l), opd(D, h * (kd + vd), l), opd(D, M, h * vd),
        opd((uint32_t)RAD_I8, M, h * vd), opd((uint32_t)RAD_F32, M, h * vd / g), opd(D, M, h * vd) };
    R4D_PICK(d);
}

extern "C" int r4d_shape_mla_kv_split(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), r = pi(p, n_p, "rope_dim");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, h * (kd + vd)), opd(D, M, r), opd(D, M, h, kd + r),
        opd(D, M, h, vd) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_dfly_sel(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), blocks = pi(p, n_p, "blocks"), bin = pi(p, n_p, "blocks_in"),
                  ratio = pi(p, n_p, "ratio");
    if (M <= 0 || blocks <= 0 || bin <= 0 || ratio <= 0 || blocks < bin + 2) return RAD_E_UNSUPPORTED;
    const int64_t S = std::max<int64_t>(1, std::min<int64_t>(pi(p, n_p, "seqs", 1), M));
    const RadOpdDesc l[] = {
        opd_idx(M, bin, S * blocks),                  /* sel -- page ids, by trunk row */
        opd_idx(M, 0, bin + 1),                       /* nsel -- 0 .. blocks_in */
        opd_idx(S, 0, M),                             /* src -- trunk rows */
        opd_idx(S, blocks, S * blocks),               /* bt -- page ids */
        opd_idx(M, 0, 2 * ratio),                     /* pos */
        opd_idx(S + 1, 0, 0, -1, RAD_OPD_F_IDX_CU),   /* cu */
        opd((uint32_t)RAD_I32, M, blocks),
        opd((uint32_t)RAD_I32, M),
        opd((uint32_t)RAD_I32, M),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_engram_ids(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), heads = pi(p, n_p, "heads"), ngram = pi(p, n_p, "ngram"),
                  msize = pi(p, n_p, "map_size");
    if (ngram < 2 || ngram > 8 || heads < 1 || heads % (ngram - 1) || msize < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx = ngram - 1, depth = ctx - 1 + M;
    auto idx64 = [](int64_t n, int64_t max, int64_t konst) {
        RadOpdDesc d = opd((uint32_t)RAD_I64, n);
        d.fill = RAD_FILL_INDEX;
        d.idx_max = max;
        d.idx_const = konst;
        return d;
    };
    const RadOpdDesc l[] = { opd_idx(M, 0, msize), opd_idx(1, depth, msize),
        opd_idx(2, 0, M, -1, RAD_OPD_F_IDX_CU), opd_idx(M, 0, 0, 1 << 20),
        opd_idx(msize, 0, 1000), idx64(ngram, 0, 1000003), idx64(heads, 0, 997),
        idx64(heads, 0, -1), opd_idx(1, 0, 0, M), opd_none(), opd((uint32_t)RAD_I32, M, heads),
        opd((uint32_t)RAD_I32, M), opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_engram_ids_multi(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), heads = pi(p, n_p, "heads"), ngram = pi(p, n_p, "ngram"),
                  msize = pi(p, n_p, "map_size"), n_layers = pi(p, n_p, "n_layers");
    if (ngram < 2 || ngram > 8 || heads < 1 || heads % (ngram - 1) || msize < 1 || n_layers < 1)
        return RAD_E_UNSUPPORTED;
    int64_t nlm = 0;
    if (__builtin_mul_overflow(n_layers, M, &nlm)) return RAD_E_UNSUPPORTED;
    const int64_t ctx = ngram - 1, depth = ctx - 1 + M;
    auto idx64_2d = [](int64_t n0, int64_t n1, int64_t max, int64_t konst) {
        RadOpdDesc d = opd((uint32_t)RAD_I64, n0, n1);
        d.fill = RAD_FILL_INDEX;
        d.idx_max = max;
        d.idx_const = konst;
        return d;
    };
    const RadOpdDesc l[] = { opd_idx(M, 0, msize), opd_idx(1, depth, msize),
        opd_idx(2, 0, M, -1, RAD_OPD_F_IDX_CU), opd_idx(M, 0, 0, 1 << 20),
        opd_idx(n_layers, msize, 1000), idx64_2d(n_layers, ngram, 0, 1000003),
        idx64_2d(n_layers, heads, 0, 997), idx64_2d(n_layers, heads, 0, -1),
        opd_idx(1, 0, 0, M), opd_none(), opd((uint32_t)RAD_I32, nlm, heads),
        opd((uint32_t)RAD_I32, M), opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_engram_norm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), H = pi(p, n_p, "heads"), n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, H * n), opd(D, H * n), opd(D, M, H * n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_engram_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hc * n), opd(D, M, n), opd_idx(M, 0, 0, 1), opd(D, hc * n),
        opd(D, hc * n), opd(D, n), opd(D, hc * n), opd(D, M, hc * n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_engram_gate_ihc_attn(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows"), group = pi(p, n_p, "group", 0);
    if (M <= 0 || n <= 0 || hc < 1 || (rows != hc && rows != 2 * hc)) return RAD_E_UNSUPPORTED;
    if (group != 0 && (group != R4D_FP8_BLOCK || (n % R4D_FP8_BLOCK) != 0))
        return RAD_E_UNSUPPORTED;
    int64_t hcn = 0;
    if (__builtin_mul_overflow(hc, n, &hcn)) return RAD_E_UNSUPPORTED;
    const bool post = rows == 2 * hc;
    const bool codes = group == R4D_FP8_BLOCK;
    const uint32_t D = dt_act(p, n_p, "dtype"), F = (uint32_t)RAD_F32;
    const RadOpdDesc l[] = { opd(D, M, hcn), opd(D, M, n), opd_idx(M, 0, 0, 1), opd(D, hcn),
        opd(D, hcn), opd(D, n), opd(D, hcn), opd(D, M, hcn), opd(F, rows, hcn),
        opd(F, post ? 2 : 1), opd(F, rows), opd(F, n), opd(D, M, n),
        post ? opd(F, M, hc) : opd_none(), opd(D, M, n),
        codes ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        codes ? opd(F, M, n / R4D_FP8_BLOCK) : opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_binary(const RadParam* p, int n_p, int operand,
                                RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mul_weight(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t wn = pi(p, n_p, "scalar") ? 1 : n;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, 1, wn), opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_fill(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_unary(const RadParam* p, int n_p, int operand,
                               RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_silu_mul(const RadParam* p, int n_p, int operand,
                                  RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    /* The gate is the first half of a [M, 2n] row, the order rad-convert fuses gate_proj and
     * up_proj in. */
    const RadOpdDesc l[] = { opd(D, M, 2 * n), opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_dsa_pool(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), ratio = pi(p, n_p, "ratio");
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M * ratio, 2 * n),
                             opd((uint32_t)RAD_F32, ratio, n),
                             opd((uint32_t)RAD_F8E4M3, M, n),
                             opd((uint32_t)RAD_F32, M, 1),
                             opd_none(),
                             opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_dsa_query(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M, n), opd((uint32_t)RAD_F8E4M3, M, n),
                             opd((uint32_t)RAD_F32, M, 1) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_dsa_query_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M, n), opd((uint32_t)RAD_I8, M, n),
                             opd((uint32_t)RAD_F32, M, 1) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_mla_attn_paged_sink(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), bs = pi(p, n_p, "block_size");
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    /* The cache row: bf16's L + R columns, or -- X-07 -- the int8 latent row's bytes, which the
     * readers of r4d_mla_sink.hip take at `kv_dtype i8` (kv_store_i8 writes them). */
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    int64_t kvrow = L + R;
    if (KV == (uint32_t)RAD_I8) {
        kvrow = r4d_row_i8::row_elems((L + R) / 2, R);
        if (kvrow <= 0) return RAD_E_UNSUPPORTED;
    }
    int64_t ctx = pi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t blocks = (ctx + bs - 1) / bs;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, L),
                                opd((uint32_t)RAD_BF16, M, h, R),
                                opd(KV, blocks, 1, bs, kvrow),
                                opd_idx(1, blocks, blocks),
                                opd_idx(1, 0, 0, ctx),
                                opd_idx(2, 0, M + 1, -1, (uint32_t)RAD_OPD_F_IDX_CU),
                                opd((uint32_t)RAD_F32, h),
                                opd((uint32_t)RAD_BF16, M, h, L),
                                /* the folded rotary's positions (optional): this geometry is the
                                 * one without them, so q_rope arrives rotated */
                                opd_none() };
    R4D_PICK(list);
}

extern "C" int r4d_shape_mla_attn_sel_sink(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), B = pi(p, n_p, "blocks"),
                  bs = pi(p, n_p, "block_size"), pages = std::max((int64_t)2, B * M);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || B <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    /* kv_dtype as the paged sink's: bf16 columns, or the int8 latent row's bytes. */
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    int64_t kvrow = L + R;
    if (KV == (uint32_t)RAD_I8) {
        kvrow = r4d_row_i8::row_elems((L + R) / 2, R);
        if (kvrow <= 0) return RAD_E_UNSUPPORTED;
    }
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, L),
                                opd((uint32_t)RAD_BF16, M, h, R),
                                opd(KV, pages, 1, bs, kvrow),
                                opd_idx(M, B, pages),
                                opd_idx(M, 0, 0, B * bs),
                                opd((uint32_t)RAD_F32, h),
                                opd((uint32_t)RAD_BF16, M, h, L),
                                opd_none() };             /* the folded rotary's positions */
    R4D_PICK(list);
}

extern "C" int r4d_shape_dsa_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), H = pi(p, n_p, "heads");
    const int64_t B = pi(p, n_p, "blocks"), S = pi(p, n_p, "seqs"), pages = S * B;
    const char* dts = r4d_pgets(p, n_p, "dtype");
    const uint32_t qk = dts && !std::strcmp(dts, "int8") ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3;
    const RadOpdDesc l[] = { opd(qk, M, H, n),
                             opd((uint32_t)RAD_F32, M, H),
                             opd((uint32_t)RAD_F32, M, H),
                             opd(qk, pages, n),
                             opd((uint32_t)RAD_F32, pages),
                             opd_idx(S, B, pages),
                             opd_idx(S + 1, 0, M, -1, RAD_OPD_F_IDX_CU),
                             opd_idx(S, 0, 0, B),
                             opd((uint32_t)RAD_F32, M, B),
                             opd_none() };
    R4D_PICK(l);
}

extern "C" int r4d_shape_rope(const RadParam* p, int n_p, int operand,
                              RadOpdDesc* out) {

    const int64_t M   = pi(p, n_p, "M");
    const int64_t hd  = pi(p, n_p, "head_dim");
    const int64_t nq  = pi(p, n_p, "n_head");
    const int64_t nkv = pi(p, n_p, "n_head_kv");
    /* The fused projection row: n_head queries, then n_head_kv each of k and v (v untouched), so
     * the width includes the V heads. `n_head_kv` 0 is the legal q-only form the gated attention
     * block issues, so only the width must be positive. */
    const int64_t row = (nq + 2 * nkv) * hd;
    /* A multi-component mode with sections takes one position per component, component-major:
     * three for the interleaved form, one per section otherwise. */
    const char* mode = rad_param_gets(p, n_p, "mode", "neox");
    const char* sec = rad_param_gets(p, n_p, "sections", nullptr);
    int64_t nc = 0;
    for (const char* q = sec; q && *q;) {
        char* e = nullptr;
        (void)std::strtoll(q, &e, 10);
        if (e == q) break;
        ++nc;
        q = e;
    }
    const bool im = !std::strcmp(mode, "imrope") || !std::strcmp(mode, "imrope_gptj");
    const bool multi = nc > 0 && (!std::strcmp(mode, "mrope") || im || !std::strcmp(mode, "axial"));
    if (multi && im) nc = 3;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, row),
        /* Not a lookup: the kernel computes sincos from the value, so any non-negative integer is
         * legal. M keeps the draw in the range a step presents. */
        multi ? opd_idx(nc, M, M) : opd_idx(M, 0, M),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_kv_store(const RadParam* p, int n_p, int operand,
                                  RadOpdDesc* out) {

    const int64_t M   = pi(p, n_p, "M");
    const int64_t hd  = pi(p, n_p, "head_dim");
    const int64_t kvh = pi(p, n_p, "n_head_kv");
    const int64_t bs  = pi(p, n_p, "block_size");
    const int64_t R   = pi(p, n_p, "rope_dim");
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    if (M <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    int64_t rowe = 2 * hd;
    if (KV == (uint32_t)RAD_I8) {
        rowe = r4d_row_i8::row_elems(hd, R);
        if (rowe <= 0) return RAD_E_UNSUPPORTED;
    }
    /* Two blocks of slack, so the slot mapping is not a dense prefix and the block index is
     * actually tested. */
    const int64_t nb = (M + bs - 1) / bs + 2;
    const RadOpdDesc l[] = {
        /* [tokens, kv_heads, head_dim], as ref spells it. The shim folds trailing extents into
         * one row pitch, so a flattened [M, kv_heads * head_dim] is the same bytes and pitch. */
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        /* A scatter destination, so no slot may repeat (two tokens on one slot race). It indexes
         * positions, n_blocks * block_size, which is no operand's leading extent. */
        opd_idx(M, 0, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE),
        opd(KV, nb, kvh, bs, rowe),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_kv_store_streamed(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M   = pi(p, n_p, "M");
    const int64_t hd  = pi(p, n_p, "head_dim");
    const int64_t kvh = pi(p, n_p, "n_head_kv");
    const int64_t bs  = pi(p, n_p, "block_size");
    const int64_t R   = pi(p, n_p, "rope_dim");
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    if (M <= 0 || hd <= 0 || kvh <= 0 || bs <= 0 || M > bs) return RAD_E_UNSUPPORTED;
    /* E4M3, bf16 or -- design note X-07 -- int8: the mirror and the ring are byte planes of the
     * same paged layout, and the mirror's row pitch is the row's byte count (twice it for bf16). */
    if (KV != (uint32_t)RAD_F8E4M3 && KV != (uint32_t)RAD_BF16 && KV != (uint32_t)RAD_I8)
        return RAD_E_UNSUPPORTED;
    int64_t rowe = 2 * hd;
    if (KV == (uint32_t)RAD_I8) {
        rowe = r4d_row_i8::row_elems(hd, R);
        if (rowe <= 0) return RAD_E_UNSUPPORTED;
    }
    const int64_t row = kvh * bs * rowe * (KV == (uint32_t)RAD_BF16 ? 2 : 1);
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd_idx(M, 0, bs, -1, RAD_OPD_F_IDX_UNIQUE),   /* slot_mapping, one block */
        opd(KV, 1, kvh, bs, rowe),                /* kv_cache -- the ring */
        opd_idx(1, 0, 1, 0),                      /* res -- the block, resident in slot 0 */
        opd((uint32_t)RAD_U8, 1, row),            /* host -- the layer's mirror */
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_logits_gemm(const RadParam* p, int n_p, int operand,
                                     RadOpdDesc* out) {

    const int64_t M  = pi(p, n_p, "M");
    const int64_t nv = pi(p, n_p, "n_vocab");
    const int64_t ne = pi(p, n_p, "n_embd");
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, ne),
        opd((uint32_t)RAD_BF16, nv, ne),
        /* F32 logits, checked by the shim: the bf16 GEMM would write bf16 pairs into the f32
         * plane, giving plausible magnitudes and wrong logits. */
        opd((uint32_t)RAD_F32, M, nv),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_attn_kv_sink(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), h = pi(p, n_p, "heads"),
                  d = pi(p, n_p, "head_dim");
    if (M <= 0 || h <= 0 || d <= 0 || N < M) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, h, d),
        opd((uint32_t)RAD_BF16, N, h, d),
        opd((uint32_t)RAD_BF16, N, h, d),
        opd_idx(2, 0, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd_idx(2, 0, N, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_F32, h),
        opd((uint32_t)RAD_BF16, M, h, d),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_scale(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, 1), opd(D, M, n) };
    R4D_PICK(l);
}

extern "C" int r4d_shape_moe_gather_inv_i8g(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const int64_t k = pi(p, n_p, "top_k"), g = pi(p, n_p, "group");
    if (M <= 0 || n <= 0 || k <= 0 || g <= 0 || n % g != 0) return RAD_E_UNSUPPORTED;
    /* The entry point's band (r4d_rad_moe_gather_inv_i8g, r4d_moe.hip): the codes need a whole
     * 256-column wave live, the sixteen-slot form needs top_k = 16, and the scale is written once a
     * `group`-wide block, which is 128 or 256 wide. */
    if (n % 256 != 0 || k != 16 || (g != 128 && g != 256)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M * k, n),
        opd(D, M, k),
        /* Distinct, as in the plain form: the table holds distinct rows of `y_expert`. */
        opd_idx(M * k, 0, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, n / g),
        opd(D, M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_row_topk(const RadParam* p, int n_p, int operand,
                                  RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t N = pi(p, n_p, "N");
    const int64_t R = pi(p, n_p, "R");
    const uint32_t D = dt_act(p, n_p, "dtype");
    if (R > 32) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, N),
        opd((uint32_t)RAD_I32, M, R),
        opd((uint32_t)RAD_F32, M, R),
        /* `pairs`, the vocab-parallel output (optional; absent with `vocab_off` zero is the
         * single-rank launch). Described, as in ref, because comparing it checks the packing: an
         * int32 id memcpy'd into the first float slot beside its value, id -1 for an unfilled
         * slot. f32 because the id travels as a bit pattern while the value must be a float. */
        opd((uint32_t)RAD_F32, M, R, 2),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_row_topk_merge(const RadParam* p, int n_p, int operand,
                                        RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t R = pi(p, n_p, "R");
    const int64_t W = pi(p, n_p, "world_size");
    if (R > 32) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        /* [M, world_size * R, 2] f32 pairs, rank r's at [r*R, (r+1)*R), an int32 id in the first
         * slot of each. Describable, unlike `sample_merge_topk`, because the plane is f32: a normal
         * fill puts a real float in the value lane the merge orders on, and the id lane reads the
         * same bits as an int32. A negative id is a pad the kernel drops, a positive one a large
         * legal id, so about half the candidates are pads and the rest are ordered without ties,
         * exercising both rules. */
        opd((uint32_t)RAD_F32, M, W * R, 2),
        opd((uint32_t)RAD_I32, M, R),
        opd((uint32_t)RAD_F32, M, R),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_quant_act_fp8(const RadParam* p, int n_p, int operand,
                                       RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const int64_t g = pi(p, n_p, "group", R4D_FP8_BLOCK);
    const uint32_t D = dt_act(p, n_p, "dtype");   /* the input's width; the output is E4M3 */
    if (g != R4D_FP8_BLOCK) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M, (n + g - 1) / g),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_quant_act_fp8_grp(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const int64_t g = pi(p, n_p, "group", 0);
    const uint32_t D = dt_act(p, n_p, "dtype");
    if (g <= 0 || g >= R4D_FP8_BLOCK) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd(D, M, n),
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M, (n + g - 1) / g),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_dequant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const int64_t g = pi(p, n_p, "group", 0);
    const uint32_t D = dt_act(p, n_p, "dtype");
    if (g <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M, (n + g - 1) / g),
        opd(D, M, n),
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_qsa_work_pool_tail(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {

    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    const int64_t r = pi(p, n_p, "ratio", 4);
    const int64_t g = pi(p, n_p, "ring", r);
    const int64_t s = pi(p, n_p, "seqs", 1);
    const int64_t W = pi(p, n_p, "work", 1);
    if (n <= 0 || r <= 0 || g < r || s <= 0 || W <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    /* The kernel tells its two position forms apart by `mode` (r4d_qsa_work_pool_tail_bf16.hip):
     * under M-RoPE `bpos` carries the group's three components (`qsa_work`'s [work, 3]) and the
     * rotary plane is an operand, while under gptj each work item has one position and the step has
     * no plane. Describing the gptj form under imrope would hand the kernel a shape it refuses.
     */
    const char* mode = rad_param_gets(p, n_p, "mode", "gptj");
    const bool im = !std::strcmp(mode, "imrope") || !std::strcmp(mode, "imrope_gptj");
    const RadOpdDesc l[] = {
        opd(D, M, n),                  /* k */
        /* Positions and cu_seqlens drawn as runs (`RAD_OPD_F_IDX_CU`, 0 .. M), which is the one
         * batch a drawn case can make legal here: the work list's bounds come off the positions
         * (`lo`, `hi`, and the `k` row a block reads is `t0 + first - p0`), so a token at a
         * position the step does not hold sends the gather past `k`'s rows -- measured on gfx1201
         * as a GPU memory fault in rad-kbench's draw of a uniform one. */
        opd_idx(M, 1, M, -1, RAD_OPD_F_IDX_CU),
        opd_idx(s + 1, 1, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd(D, s, 1, g, n),            /* the tail state, [slots, heads, ring, n] */
        opd_idx(s, 1, s),              /* the state row, one column */
        opd_idx(s, W, W),              /* the block-key block table */
        opd((uint32_t)RAD_F32, n, n),  /* wv */
        opd((uint32_t)RAD_F32, n, n),  /* wg */
        opd((uint32_t)RAD_F32, r, n),  /* ape */
        opd((uint32_t)RAD_F32, n),     /* gain: one row, as the kernel reads it */
        im ? opd_idx(3, M, M) : opd_none(),   /* rope: the step's three planes, or none */
        opd((uint32_t)RAD_I32, W),     /* page */
        im ? opd_idx(W, 3, M) : opd_idx(W, 0, M),   /* bpos: [work, 3] under M-RoPE */
        opd((uint32_t)RAD_I32, s),     /* nc */
        opd(D, W, 1, r, n / r),        /* cache: the pool's page, at most `work` of them */
    };
    R4D_PICK(l);
}

extern "C" int r4d_shape_qsa_select(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {

    const int64_t M  = pi(p, n_p, "M");
    const int64_t nb = pi(p, n_p, "blocks");
    const int64_t k  = pi(p, n_p, "topk");
    if (nb <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const int64_t r = pi(p, n_p, "ratio", 4);
    const int64_t s = pi(p, n_p, "seqs", 1);
    if (s <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, nb),
        opd_idx(s, nb, nb),                   /* page ids, and they index nothing wider */
        opd_idx(s, 1, nb + 1),                /* complete blocks per sequence, at most nb */
        opd_idx(M, 1, nb * r),                /* the query's own position */
        opd_idx(s + 1, 1, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_I32, M, k + 1),
        opd((uint32_t)RAD_I32, M),
        opd((uint32_t)RAD_I32, M),
    };
    R4D_PICK(l);
}
