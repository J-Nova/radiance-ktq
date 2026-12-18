// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_shapes.cpp -- operand shape and content descriptions for libr4d_qwen4_prefill.
 *
 * Pure host C++ (no <hip/hip_runtime.h>).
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

}  /* namespace */

/* attn_paged_gate_had_quant (11 operands):
 *   q, kv_cache, block_table, seqused, k_descale?, v_descale?, cu_seqlens?, out, gate, q8, q8_scale. */
extern "C" int r4d_shape_attn_qsa_ghq(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t q_len  = pi(p, n_p, "q_len", 1);
    const int64_t hd     = pi(p, n_p, "head_dim", 256);
    const int64_t gqa    = pi(p, n_p, "gqa", 8);
    const int64_t bs     = pi(p, n_p, "block_size", 4);
    const int64_t n_head = pi(p, n_p, "n_head", gqa);
    const int64_t seqs   = pi(p, n_p, "max_seqs", 1);
    const int64_t mctx   = pi(p, n_p, "max_ctx", 64);
    const int64_t grp    = pi(p, n_p, "group", 128);
    if (q_len <= 0 || hd <= 0 || gqa <= 0 || bs <= 0 || n_head <= 0 || seqs <= 0 ||
        mctx <= 0 || grp <= 0 || (hd % grp) != 0 || (n_head % gqa) != 0)
        return RAD_E_UNSUPPORTED;

    const int64_t kv_h   = n_head / gqa;
    const int64_t nblk   = (mctx + bs - 1) / bs;
    const int64_t tot_q  = seqs * q_len;
    const int64_t rowb   = 2 * hd + 4;
    const uint32_t qdt   = dt_act(p, n_p, "q_dtype");

    const RadOpdDesc l[11] = {
        opd(qdt, tot_q, n_head, hd),
        opd((uint32_t)RAD_U8, nblk, kv_h, bs, rowb),
        opd_idx(seqs, nblk, nblk),
        opd_idx(seqs, 0, mctx + 1),
        opd_absent(),
        opd_absent(),
        opd_absent(),
        opd(qdt, tot_q, n_head, hd),
        opd(qdt, tot_q * n_head, hd),
        opd((uint32_t)RAD_I8, tot_q * n_head, hd),
        opd((uint32_t)RAD_F32, tot_q * n_head, hd / grp),
    };
    R4D_PICK(l);
}
