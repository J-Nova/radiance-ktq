// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth
// SPDX-FileCopyrightText: Copyright 2026 eddie168
/* r4d_shapes.cpp -- operand shape and content descriptions for libr4d_qwen4moe.
 *
 * Pure host C++ (no <hip/hip_runtime.h>), covering qsa_score, fused TP1/TP2
 * BF16 HyperConn junctions, f32-logit router ops, and opt-in f32-residual
 * HyperConn, PLE, and gather ops.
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

RadOpdDesc opd_absent() {
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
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

void fill_hc_read_tail(const RadParam* p, int n_p, int64_t M, int64_t n, int64_t hc,
                       int64_t lr, uint32_t D, RadOpdDesc* tail) {
    const int64_t hn  = hc * n;
    const int64_t inj = pi(p, n_p, "inject", 1);
    const int64_t grp = pi(p, n_p, "group", 0);
    const int64_t rot = pi(p, n_p, "rotate", 0);
    const int64_t ng  = (grp > 0) ? (n / grp) : 0;

    tail[0] = opd((uint32_t)RAD_F32, hn);
    tail[1] = opd(D, lr, hn);
    tail[2] = opd(D, hn, lr);
    tail[3] = inj ? opd(D, hc, hn) : opd_absent();
    tail[4] = opd(D, M, n);
    tail[5] = inj ? opd(D, M, hc) : opd_absent();
    tail[6] = (grp > 0 && ng > 0) ? opd((uint32_t)RAD_F8E4M3, M, n) : opd_absent();
    tail[7] = (grp > 0 && ng > 0) ? opd((uint32_t)RAD_F32, M, ng) : opd_absent();
    tail[8] = (rot && grp > 0 && ng > 0) ? opd((uint32_t)RAD_F8E4M3, M, n) : opd_absent();
    tail[9] = (rot && grp > 0 && ng > 0) ? opd((uint32_t)RAD_F32, M, ng) : opd_absent();
}

void fill_hc_read_f32_tail(const RadParam* p, int n_p, int64_t M, int64_t n, int64_t hc,
                           int64_t lr, RadOpdDesc* tail) {
    const int64_t hn  = hc * n;
    const int64_t inj = pi(p, n_p, "inject", 1);
    const int64_t grp = pi(p, n_p, "group", 0);
    const int64_t rot = pi(p, n_p, "rotate", 0);
    const int64_t ng  = (grp > 0) ? (n / grp) : 0;

    tail[0] = opd((uint32_t)RAD_F32, hn);
    tail[1] = opd((uint32_t)RAD_BF16, lr, hn);
    tail[2] = opd((uint32_t)RAD_BF16, hn, lr);
    tail[3] = inj ? opd((uint32_t)RAD_BF16, hc, hn) : opd_absent();
    tail[4] = opd((uint32_t)RAD_BF16, M, n);
    tail[5] = inj ? opd((uint32_t)RAD_F32, M, hc) : opd_absent();
    tail[6] = (grp > 0 && ng > 0) ? opd((uint32_t)RAD_F8E4M3, M, n) : opd_absent();
    tail[7] = (grp > 0 && ng > 0) ? opd((uint32_t)RAD_F32, M, ng) : opd_absent();
    tail[8] = (rot && grp > 0 && ng > 0) ? opd((uint32_t)RAD_F8E4M3, M, n) : opd_absent();
    tail[9] = (rot && grp > 0 && ng > 0) ? opd((uint32_t)RAD_F32, M, ng) : opd_absent();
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
        opd_absent(),
    };
    R4D_PICK(l);
}

/* ar_hc_write_read (13 operands): y, inj_in, h, w, mix_down, mix_up, inject_w?,
 * x, inj?, q?, scale?, rq?, rscale?. */
extern "C" int r4d_shape_ar_hc_write_read(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    const int64_t lr = pi(p, n_p, "lowrank");
    if (M <= 0 || n <= 0 || hc <= 1 || lr <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    RadOpdDesc l[13];
    l[0] = opd(D, M, n);
    l[1] = opd(D, M, hc);
    l[2] = opd(D, M, hc * n);
    fill_hc_read_tail(p, n_p, M, n, hc, lr, D, l + 3);
    R4D_PICK(l);
}

/* gather_hc_write: ye, ew, sorted_tok, shared?, shared_gate?, y, inj, h. */
extern "C" int r4d_shape_gather_hc_write(const RadParam* p, int n_p, int operand,
                                         RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    const int64_t k  = pi(p, n_p, "top_k");
    if (M <= 0 || n <= 0 || hc <= 1 || k <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const char* act = r4d_pgets(p, n_p, "act");
    const bool has_shared = (act && std::strcmp(act, "sigmoid") == 0);
    const RadOpdDesc l[] = {
        opd(D, M * k, n),
        opd(D, M, k),
        opd_idx(M * k, 0, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        has_shared ? opd(D, M, n) : opd_absent(),
        has_shared ? opd(D, M) : opd_absent(),
        opd(D, M, n),
        opd(D, M, hc),
        opd(D, M, hc * n),
    };
    R4D_PICK(l);
}

/* gather_hc_write_read / ar_gather_hc_write_read: gather_hc_write's 8 + hc_read tail's 10. */
extern "C" int r4d_shape_gather_hc_write_read(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    const int64_t k  = pi(p, n_p, "top_k");
    const int64_t lr = pi(p, n_p, "lowrank");
    if (M <= 0 || n <= 0 || hc <= 1 || k <= 0 || lr <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const char* act = r4d_pgets(p, n_p, "act");
    const bool has_shared = (act && std::strcmp(act, "sigmoid") == 0);
    RadOpdDesc l[18];
    l[0] = opd(D, M * k, n);
    l[1] = opd(D, M, k);
    l[2] = opd_idx(M * k, 0, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE);
    l[3] = has_shared ? opd(D, M, n) : opd_absent();
    l[4] = has_shared ? opd(D, M) : opd_absent();
    l[5] = opd(D, M, n);
    l[6] = opd(D, M, hc);
    l[7] = opd(D, M, hc * n);
    fill_hc_read_tail(p, n_p, M, n, hc, lr, D, l + 8);
    R4D_PICK(l);
}

/* router_topk_f32: f32 logits [M, ne], i32 expert_ids [M, k], bf16 expert_w [M, k]. */
extern "C" int r4d_shape_router_topk_f32(const RadParam* p, int n_p, int operand,
                                         RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t ne = pi(p, n_p, "n_expert");
    const int64_t k  = pi(p, n_p, "top_k");
    if (M <= 0 || M > 65535 || ne <= 0 || ne > 512 || k <= 0 || k > ne || k > 32)
        return RAD_E_UNSUPPORTED;
    if (dt_act(p, n_p, "dtype") != (uint32_t)RAD_F32) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, ne),
        opd((uint32_t)RAD_I32, M, k),
        opd((uint32_t)RAD_BF16, M, k),
    };
    R4D_PICK(l);
}

/* router_topk_scatter_f32: logits, expert_ids, expert_w, sorted_tok, expert_offset, expert_count. */
extern "C" int r4d_shape_router_topk_scatter_f32(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t ne = pi(p, n_p, "n_expert");
    const int64_t k  = pi(p, n_p, "top_k");
    const int64_t nl = pi(p, n_p, "n_local", ne);
    if (M <= 0 || M > 1024 || ne <= 0 || ne > 512 || k <= 0 || k > ne || k > 32)
        return RAD_E_UNSUPPORTED;
    if (M * k > 1024 || nl <= 0 || nl > ne) return RAD_E_UNSUPPORTED;
    if (dt_act(p, n_p, "dtype") != (uint32_t)RAD_F32) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, ne),
        opd((uint32_t)RAD_I32, M, k),
        opd((uint32_t)RAD_BF16, M, k),
        opd((uint32_t)RAD_I32, M * k),
        opd((uint32_t)RAD_I32, nl + 1),
        opd((uint32_t)RAD_I32, nl),
    };
    R4D_PICK(l);
}

/* router_gemm_topk_scatter_f32: a, b, gate_b?, logits(f32), ids, ew, sorted, offset, count, gate?. */
extern "C" int r4d_shape_router_gemm_topk_scatter_f32(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t K  = pi(p, n_p, "K");
    const int64_t ne = pi(p, n_p, "n_expert");
    const int64_t k  = pi(p, n_p, "top_k");
    const int64_t nl = pi(p, n_p, "n_local", ne);
    if (M <= 0 || M > 64 || K < 16 || (K % 16) != 0 || ne <= 0 || ne > 512 ||
        k <= 0 || k > ne || k > 32)
        return RAD_E_UNSUPPORTED;
    if (M * k > 1024 || nl <= 0 || nl > ne) return RAD_E_UNSUPPORTED;
    if (dt_act(p, n_p, "dtype") != (uint32_t)RAD_F32) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, K),
        opd((uint32_t)RAD_BF16, ne, K),
        opd((uint32_t)RAD_BF16, 1, K),
        opd((uint32_t)RAD_F32, M, ne),
        opd((uint32_t)RAD_I32, M, k),
        opd((uint32_t)RAD_BF16, M, k),
        opd((uint32_t)RAD_I32, M * k),
        opd((uint32_t)RAD_I32, nl + 1),
        opd((uint32_t)RAD_I32, nl),
        opd((uint32_t)RAD_BF16, M, 1),
    };
    R4D_PICK(l);
}

/* hc_enter_f32: bf16 x [M, n] -> f32 h [M, hc*n]. */
extern "C" int r4d_shape_hc_enter_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    if (M <= 0 || n <= 0 || hc <= 1) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32, M, hc * n),
    };
    R4D_PICK(l);
}

/* hc_write_f32: bf16 y [M, n], f32 inj [M, hc], f32 h [M, hc*n]. */
extern "C" int r4d_shape_hc_write_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    if (M <= 0 || n <= 0 || hc <= 1) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32, M, hc),
        opd((uint32_t)RAD_F32, M, hc * n),
    };
    R4D_PICK(l);
}

/* hc_read_f32 (11 operands): f32 h + f32 read tail. */
extern "C" int r4d_shape_hc_read_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    const int64_t lr = pi(p, n_p, "lowrank");
    if (M <= 0 || n <= 0 || hc <= 1 || lr <= 0) return RAD_E_UNSUPPORTED;
    RadOpdDesc l[11];
    l[0] = opd((uint32_t)RAD_F32, M, hc * n);
    fill_hc_read_f32_tail(p, n_p, M, n, hc, lr, l + 1);
    R4D_PICK(l);
}

/* hc_write_read_f32 (12 operands): f32 h + f32 read tail + f32 inj_prev. */
extern "C" int r4d_shape_hc_write_read_f32(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    const int64_t lr = pi(p, n_p, "lowrank");
    if (M <= 0 || n <= 0 || hc <= 1 || lr <= 0) return RAD_E_UNSUPPORTED;
    RadOpdDesc l[12];
    l[0] = opd((uint32_t)RAD_F32, M, hc * n);
    fill_hc_read_f32_tail(p, n_p, M, n, hc, lr, l + 1);
    l[11] = opd((uint32_t)RAD_F32, M, hc);
    R4D_PICK(l);
}

/* gather_hc_write_f32 (8 operands): bf16 ye/ew/sh/sg/y, i32 sorted_tok, f32 inj & h. */
extern "C" int r4d_shape_gather_hc_write_f32(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    const int64_t k  = pi(p, n_p, "top_k");
    if (M <= 0 || n <= 0 || hc <= 1 || k <= 0) return RAD_E_UNSUPPORTED;
    const char* act = r4d_pgets(p, n_p, "act");
    const bool has_shared = (act && std::strcmp(act, "sigmoid") == 0);
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M * k, n),
        opd((uint32_t)RAD_BF16, M, k),
        opd_idx(M * k, 0, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
        has_shared ? opd((uint32_t)RAD_BF16, M, n) : opd_absent(),
        has_shared ? opd((uint32_t)RAD_BF16, M) : opd_absent(),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32, M, hc),
        opd((uint32_t)RAD_F32, M, hc * n),
    };
    R4D_PICK(l);
}

/* gather_hc_write_read_f32 / ar_gather_hc_write_read_f32 (18 operands). */
extern "C" int r4d_shape_gather_hc_write_read_f32(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    const int64_t k  = pi(p, n_p, "top_k");
    const int64_t lr = pi(p, n_p, "lowrank");
    if (M <= 0 || n <= 0 || hc <= 1 || k <= 0 || lr <= 0) return RAD_E_UNSUPPORTED;
    const char* act = r4d_pgets(p, n_p, "act");
    const bool has_shared = (act && std::strcmp(act, "sigmoid") == 0);
    RadOpdDesc l[18];
    l[0] = opd((uint32_t)RAD_BF16, M * k, n);
    l[1] = opd((uint32_t)RAD_BF16, M, k);
    l[2] = opd_idx(M * k, 0, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE);
    l[3] = has_shared ? opd((uint32_t)RAD_BF16, M, n) : opd_absent();
    l[4] = has_shared ? opd((uint32_t)RAD_BF16, M) : opd_absent();
    l[5] = opd((uint32_t)RAD_BF16, M, n);
    l[6] = opd((uint32_t)RAD_F32, M, hc);
    l[7] = opd((uint32_t)RAD_F32, M, hc * n);
    fill_hc_read_f32_tail(p, n_p, M, n, hc, lr, l + 8);
    R4D_PICK(l);
}

/* ar_hc_write_read_f32 (13 operands): bf16 y, f32 inj_in, f32 h + f32 read tail. */
extern "C" int r4d_shape_ar_hc_write_read_f32(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    const int64_t lr = pi(p, n_p, "lowrank");
    if (M <= 0 || n <= 0 || hc <= 1 || lr <= 0) return RAD_E_UNSUPPORTED;
    RadOpdDesc l[13];
    l[0] = opd((uint32_t)RAD_BF16, M, n);
    l[1] = opd((uint32_t)RAD_F32, M, hc);
    l[2] = opd((uint32_t)RAD_F32, M, hc * n);
    fill_hc_read_f32_tail(p, n_p, M, n, hc, lr, l + 3);
    R4D_PICK(l);
}

/* ple_gate_f32 (8 operands): bf16 k, f32 q, bf16 v, f32 wk/wq/wc, bf16 gv/gvn. */
extern "C" int r4d_shape_ple_gate_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t hc = pi(p, n_p, "hc");
    if (M <= 0 || n <= 0 || hc <= 1) return RAD_E_UNSUPPORTED;
    const int64_t hn = hc * n;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, hn),
        opd((uint32_t)RAD_F32, M, hn),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32, hn),
        opd((uint32_t)RAD_F32, hn),
        opd((uint32_t)RAD_F32, hn),
        opd((uint32_t)RAD_BF16, M, hn),
        opd((uint32_t)RAD_BF16, M, hn),
    };
    R4D_PICK(l);
}

/* add_f32_bf16 (3 operands): f32 a, bf16 b -> f32 y. */
extern "C" int r4d_shape_add_f32_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, n),
        opd((uint32_t)RAD_BF16, M, n),
        opd((uint32_t)RAD_F32, M, n),
    };
    R4D_PICK(l);
}

/* gather_rows_f32 (3 operands): f32 x, i32 idx -> f32 or bf16 y. */
extern "C" int r4d_shape_gather_rows_f32(const RadParam* p, int n_p, int operand,
                                         RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M");
    const int64_t n = pi(p, n_p, "n");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const char* od = r4d_pgets(p, n_p, "out_dtype");
    uint32_t ydt = (uint32_t)RAD_F32;
    if (od && od[0]) {
        if (std::strcmp(od, "bf16") == 0) ydt = (uint32_t)RAD_BF16;
        else if (std::strcmp(od, "f32") != 0) return RAD_E_UNSUPPORTED;
    }
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, n),
        opd_idx(M, 0, M),
        opd(ydt, M, n),
    };
    R4D_PICK(l);
}
